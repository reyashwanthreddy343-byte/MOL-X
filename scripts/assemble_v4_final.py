"""Assemble docs/manuscript_v4_full.md + docs/manuscript_v4_clean.md and run Stage 8 checks (1)-(10)."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARTS = ROOT / "docs" / "v4_parts"
FULL_OUT = ROOT / "docs" / "manuscript_v4_full.md"
CLEAN_OUT = ROOT / "docs" / "manuscript_v4_clean.md"

partA = (PARTS / "10_partA.md").read_text(encoding="utf-8").strip()
partB = (PARTS / "20_partB.md").read_text(encoding="utf-8").strip()
partC = (PARTS / "30_partC.md").read_text(encoding="utf-8").strip()
front_all = (PARTS / "40_frontmatter.md").read_text(encoding="utf-8").strip()

# Print Stage 1-4 word counts
for nm, txt, mn in (("10_partA.md", partA, 1400), ("20_partB.md", partB, 1100),
                    ("30_partC.md", partC, 1600), ("40_frontmatter.md", front_all, 500)):
    wc = len(re.sub(r"<!--.*?-->", "", txt).split())
    print(f"STAGE CHECK {nm}: {'OK' if wc >= mn else 'FAILED'} {wc}")

how_to_read, rest = front_all.split("### Questions This Paper Answers", 1)
questions_block, appendix_block = rest.split("### Appendix A. Plain-Language Glossary", 1)
questions_block = "### Questions This Paper Answers\n" + questions_block.strip()
appendix_block = "## Appendix A. Plain-Language Glossary\n" + appendix_block.strip()

src = (ROOT / "MOL-X_manuscript_v4.md").read_text(encoding="utf-8")

# Insert "How to read this paper" after Plain-Language Summary
src = src.replace(
    "## 1. Introduction",
    how_to_read.strip() + "\n\n---\n\n## 1. Introduction",
    1,
)

# Insert "Questions This Paper Answers" before "## 2. Domain Foundations"
src = src.replace(
    "## 2. Domain Foundations",
    questions_block + "\n\n---\n\n## 2. Domain Foundations",
    1,
)

# Replace Sec. 2 body with Parts A, B, C + Stage 5 figures F1-F4
sec2_new = f"""## 2. Domain Foundations

{partA}

![F1: Biology ladder and local 1IEP contacts](docs/figures_v4/F1_biology_ladder.png)

*Figure F1. (A) Schematic sequence-to-fold progression. (B) Real heavy-atom N/O contacts <= 3.5 A computed from local 1iep_protein.pdb and 1iep_ligand.sdf. (C) Summary showing redocking pose recovery (4/5 < 2.0 A) vs scoring power (r = -0.3337, p = 0.1111, n = 24). What this does NOT establish: distance alone does not prove hydrogen orientation, and pose recovery does not prove affinity ranking.*

{partB}

![F2: Real RDKit molecule chemistry examples](docs/figures_v4/F2_molecule_ladder.png)

*Figure F2. Real RDKit-rendered examples of ionization (acetic acid vs acetate), tautomerism (acetone vs prop-1-en-2-ol), and chirality (L-alanine). What this does NOT establish: neutral forms do not represent dominant protonation states at every protein pocket pH.*

{partC}

![F3: Three separated MOL-X tasks](docs/figures_v4/F3_three_tasks.png)

*Figure F3. Side-by-side summary of MOL-X's two 2D tasks (scorer, VAE) and one 3D task (docking checks). What this does NOT establish: success on one task does not transfer to the others.*

![F4: VAE posterior collapse vs heuristic mitigation](docs/figures_v4/F4_vae_collapse.png)

*Figure F4. Schematic contrast between v1_collapsed and v3 final after applying free bits, KL warmup, and word dropout. What this does NOT establish: passing heuristic KL and gap thresholds does not guarantee lower FCD or better chemical quality.*
"""

src = re.sub(r"## 2\. Domain Foundations.*?(?=---\s*\n\s*## 3\. Study Design)", lambda _: sec2_new + "\n", src, flags=re.S)

# Stage 7 fixes (b)-(g)
src = src.replace(
    "Instead, ligand-only models learn broad ligand-intrinsic priors—such as size, lipophilicity, ring density, and chemical series associated with tighter binding across published PDBbind assays—a known bias documented by Wallach and Heifets (2018) [3] [VERIFY] and Volkov et al. (2022) [5] [VERIFY]. Because the same ligand can appear in original `train.csv` bound to several different proteins (`1,758` duplicate SMILES rows), the scorer averages away target dependence.",
    "Instead, ligand-only models may exploit ligand-intrinsic regularities; we did not test which. Wallach and Heifets (2018) [3] [VERIFY] and Volkov et al. (2022) [5] [VERIFY] reported that ligand-only information can explain much of benchmark performance. Because the same ligand can appear in original `train.csv` bound to several different proteins (`1,758` <!-- [derived: train.csv duplicate smiles] --> duplicate SMILES rows), the scorer averages away target dependence.",
)
src = src.replace(
    "Factors absent from rigid non-covalent docking—desolvation, explicit waters, conformational entropy, and receptor flexibility—strongly affect affinity even when a pose looks geometrically accurate.",
    "Factors only partly captured by Vina's empirical score—desolvation, explicit waters, conformational entropy, and receptor flexibility—strongly affect affinity even when a pose looks geometrically accurate.",
)
src = src.replace(
    "so these differences are sensitivity observations rather than strictly paired comparisons.",
    "so these differences are sensitivity observations rather than strictly paired comparisons. Furthermore, the FCD reference set changed with standardization and STONED-style dropped 5/9/7 untokenizable SMILES, so FCD is not strictly comparable.",
)
# Delete Q9, turn Q10 into plain subsection
src = re.sub(r"#### Q9\..*?\n.*?\n\n", "", src, flags=re.S)
src = src.replace("#### Q10. What should small academic labs prioritize before trusting a pipeline?", "### Practical Recommendations")

# Fix Part D VAE-vs-STONED row
src = src.replace(
    "| VAE fidelity vs STONED-style | FCD `13.4986` <!-- [standard_metrics.json] --> vs `7.1995` <!-- [standard_metrics.json] -->; SNN `0.2367` <!-- [standard_metrics.json] --> vs `0.3776` <!-- [standard_metrics.json] --> | `standard_metrics.json` | Not supported—STONED-style scores better on FCD & SNN | **weak** |",
    "| VAE fidelity vs STONED-style | FCD `13.4986` <!-- [standard_metrics.json] --> vs `7.1995` <!-- [standard_metrics.json] -->; SNN `0.2367` <!-- [standard_metrics.json] --> vs `0.3776` <!-- [standard_metrics.json] --> | `standard_metrics.json` | FCD and SNN at or better than baseline over >= 5 seeds on a protein-aware split | **not supported (baseline better)** |",
)

# Fix Table 8 heavy-atom counts to exact redocking.json values
src = src.replace(
    """| 1X70 | Non-covalent | -9.106 | 0.4770 | Exact match | Yes |
| 1IEP | ABL1 kinase / imatinib | -12.460 | 0.8593 | Exact match | Yes |
| 2B8L | Non-covalent | -10.860 | 1.1665 | Exact match | Yes |
| 1HVR | HIV-1 protease (borderline) | -10.770 | 1.9828 | 46 / 48 (mismatch) | Yes |
| 6LU7 | SARS-CoV-2 Mpro / covalent N3 | -7.673 | 4.0306 | Exact match | No |""",
    """| 1X70 | Non-covalent | -9.106 | 0.4770 | 28 / 28 | Yes |
| 1IEP | ABL1 kinase / imatinib | -12.460 | 0.8593 | 37 / 37 | Yes |
| 2B8L | Non-covalent | -10.860 | 1.1665 | 41 / 41 | Yes |
| 1HVR | HIV-1 protease (borderline) | -10.770 | 1.9828 | 46 / 48 (mismatch) | Yes |
| 6LU7 | SARS-CoV-2 Mpro / covalent N3 | -7.673 | 4.0306 | 49 / 44 (mismatch) | No |""",
)

# Remove banned "drug-like" phrasing about generated molecules
src = src.replace("high-quality drug-like", "higher-QED")

# Append Appendix A before Supplementary Information
src = src.replace(
    "## Supplementary Information",
    appendix_block + "\n\n---\n\n## Supplementary Information",
    1,
)

# Sequential table renumbering in captions (*Table N. ...)
tbl_counter = 0
def renum_tbl(m):
    global tbl_counter
    tbl_counter += 1
    return f"*Table {tbl_counter}."
src = re.sub(r"\*Table \d+\.", renum_tbl, src)

# Fix path prefix for existing v4 figures so links work from docs/
src = src.replace("](figures_v4/", "](../figures_v4/")
src = src.replace("](docs/figures_v4/", "](figures_v4/")

FULL_OUT.write_text(src, encoding="utf-8")
clean = re.sub(r"\s*<!--.*?-->", "", src)
CLEAN_OUT.write_text(clean, encoding="utf-8")

# === STAGE 8 CHECKS ===
print("\n=== STAGE 8 CHECKS ===")
# (2) Section word counts
cur, buf, scounts = "Header", [], []
for l in clean.splitlines():
    if l.startswith("## "):
        scounts.append((cur, len("\n".join(buf).split())))
        cur, buf = l[3:].strip(), []
    else:
        buf.append(l)
scounts.append((cur, len("\n".join(buf).split())))
print("(2) Section | Words")
for s, w in scounts:
    print(f"    {s} | {w}")
print(f"    TOTAL | {sum(w for _, w in scounts)}")

# (4) Question headings
qh = re.findall(r"^#{2,4}\s+(?:[A-Z]\d+\.\s+)?Q[:.].*$|^#{2,4}\s+Q\d+\..*$", clean, re.M)
print(f"(4) Question headings: {len(qh)} (target >= 10)")

# (5) Markers
for mk in ("[VERIFY]", "[AUTHORS CONFIRM]", "[PENDING]"):
    lines_m = [i for i, l in enumerate(clean.splitlines(), 1) if mk in l]
    print(f"(5) {mk}: {len(lines_m)} lines -> {lines_m}")

# (6) Banned words
bpat = re.compile(r"physics[- ]aware|state[- ]of[- ]the[- ]art|outperforms", re.IGNORECASE)
bhits = [(i, l.strip()[:80]) for i, l in enumerate(clean.splitlines(), 1) if bpat.search(l)]
print(f"(6) Banned words hits: {len(bhits)}")

# (7) Duplicate paragraphs
paras = [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip() and p.strip() != "---"]
dups = sum(1 for c in Counter(hashlib.sha256(p.encode()).hexdigest() for p in paras).values() if c > 1)
print(f"(7) Duplicate paragraphs: {dups}")

# (8) Missing images
imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", clean)
missing_imgs = [im for im in imgs if not (FULL_OUT.parent / im).resolve().exists()]
print(f"(8) Images referenced={len(imgs)} | Missing={missing_imgs}")

# (9) Duplicate table numbers
tnums = re.findall(r"^\*Table (\d+)\.", clean, re.M)
tdups = [k for k, c in Counter(tnums).items() if c > 1]
print(f"(9) Tables={len(tnums)} | Duplicate table numbers={tdups}")

# (10) First heading of Sec 2
m2 = re.search(r"## 2\. Domain Foundations\s+###\s+(.*)", clean)
print(f"(10) First heading of Sec. 2: {m2.group(1).strip() if m2 else 'NOT FOUND'}")
