"""Generate 300-dpi matplotlib schematic figures for docs/manuscript_v3_domain.md."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures_v3"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, title, body, fc="#f1f5f9", ec="#334155", title_color="#0f172a"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                       linewidth=1.5, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
            fontsize=8.3, color="#334155", linespacing=1.3)


def arrow(ax, x1, y1, x2, y2):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
                        linewidth=1.6, color="#475569")
    ax.add_patch(a)


def make_foundations():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Pocket + ligand cartoon
    p_bg = FancyBboxPatch((0.02, 0.22), 0.21, 0.56, boxstyle="round,pad=0.02,rounding_size=0.04",
                          linewidth=1.6, edgecolor="#0f766e", facecolor="#ccfbf1")
    ax.add_patch(p_bg)
    ax.text(0.125, 0.70, "Protein Pocket", ha="center", va="center", fontsize=10, fontweight="bold", color="#115e59")
    ax.add_patch(Circle((0.125, 0.45), 0.085, facecolor="#ffffff", edgecolor="#0f766e", linewidth=1.4, linestyle="--"))
    ax.add_patch(Circle((0.125, 0.45), 0.042, facecolor="#f59e0b", edgecolor="#92400e", linewidth=1.3))
    ax.text(0.125, 0.45, "L", ha="center", va="center", fontsize=9, fontweight="bold", color="#78350f")
    ax.text(0.125, 0.29, "PDBbind v2020R1\ncomplex (P + L)", ha="center", va="center", fontsize=7.8, color="#134e4a")

    arrow(ax, 0.245, 0.50, 0.295, 0.50)
    box(ax, 0.30, 0.24, 0.20, 0.52, "Binding Affinity",
        "Exact '=' measurements\nKd or Ki (kept separate\nfrom IC50 assay values)",
        fc="#fef3c7", ec="#b45309", title_color="#78350f")

    arrow(ax, 0.515, 0.50, 0.565, 0.50)
    box(ax, 0.57, 0.24, 0.19, 0.52, "Unit Conversion",
        "mM / uM / nM / pM / fM\nconverted to Molar (M)\nno heuristic proxy",
        fc="#e0f2fe", ec="#0369a1", title_color="#0c4a6e")

    arrow(ax, 0.775, 0.50, 0.825, 0.50)
    box(ax, 0.83, 0.24, 0.15, 0.52, "pAff Target",
        "pAff = -log10(M)\n(higher = tighter\nbinding affinity)",
        fc="#dcfce7", ec="#15803d", title_color="#14532d")

    ax.set_title("Foundational Data Flow: Protein-Ligand Complex to Standardized Affinity Label (pAff)",
                 fontsize=11.5, fontweight="bold", pad=10, color="#0f172a")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_foundations.png", dpi=300)
    plt.close(fig)


def make_pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top row: curation -> split
    box(ax, 0.03, 0.68, 0.22, 0.22, "1. Data Curation",
        "PDBbind v2020R1 index\nExact '=' Kd/Ki vs IC50\nRDKit sanitize & audit",
        fc="#e0f2fe", ec="#0369a1")
    arrow(ax, 0.26, 0.79, 0.31, 0.79)
    box(ax, 0.32, 0.68, 0.26, 0.22, "2. Leakage-Checked Split",
        "Bemis-Murcko scaffold (80/10/10)\nZero SMILES / scaffold overlap\n+ E1 random & protein proxy\n+ E2 charge standardization",
        fc="#fef3c7", ec="#b45309")

    # Branching to 3 tracks
    arrow(ax, 0.59, 0.79, 0.64, 0.84)
    arrow(ax, 0.59, 0.76, 0.64, 0.52)
    arrow(ax, 0.59, 0.73, 0.64, 0.20)

    box(ax, 0.65, 0.72, 0.31, 0.21, "Track A: Affinity Scorer",
        "Morgan FP (2048-bit, r=2)\nTrain-mean, RF, ligand-only MLP\nVal-only tuning, 5 seeds",
        fc="#ede9fe", ec="#6d28d9")
    box(ax, 0.65, 0.40, 0.31, 0.22, "Track B: Molecule Generator",
        "SELFIES GRU VAE (latent=64)\nv1 collapsed / v3a / v3 final\nvs STONED-style & train ref",
        fc="#dcfce7", ec="#15803d")
    box(ax, 0.65, 0.08, 0.31, 0.22, "Track C: Local Vina Docking",
        "meeko prep (5 local targets)\nFresh-conformer redocking\n+ 30-complex scoring-power probe",
        fc="#fee2e2", ec="#b91c1c")

    # Bottom synthesis bar
    box(ax, 0.03, 0.14, 0.55, 0.26, "3. Separated Metrics & Evidence Synthesis",
        "Scorer: Pearson r, Spearman rho, RMSE, MAE, bootstrap CI, Wilcoxon\n"
        "Generator: validity, uniqueness, novelty, IntDiv, FCD, SNN, QED, SA, Brenk\n"
        "Docking: element-aware RMSD (< 2.0 A), scoring-power correlation\n"
        "No wet-lab claim; every number tagged to scripts/results_v2 or v3 JSON",
        fc="#f1f5f9", ec="#334155")

    arrow(ax, 0.64, 0.48, 0.59, 0.30)
    arrow(ax, 0.64, 0.19, 0.59, 0.24)
    arrow(ax, 0.45, 0.67, 0.31, 0.41)

    ax.set_title("MOL-X Evaluation Pipeline: Separated Tracks and Evidence Boundaries",
                 fontsize=11.5, fontweight="bold", pad=8, color="#0f172a")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_pipeline.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_foundations()
    make_pipeline()
    print("Wrote fig_foundations.png and fig_pipeline.png")
