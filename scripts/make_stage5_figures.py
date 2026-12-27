"""Generate Stage 5 figures in docs/figures_v4/ (300 dpi, colour-blind-safe, real RDKit structures)."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures_v4"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREEN, VERM, PURPLE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"


def make_f1():
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    # Panel 1: chain -> fold (schematic)
    ax = axes[0]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    xs = np.linspace(0.08, 0.92, 9)
    ys = 0.72 + 0.06 * np.sin(np.linspace(0, 3 * np.pi, 9))
    ax.plot(xs, ys, "-o", color=BLUE, lw=2, markersize=7)
    ax.text(0.5, 0.88, "A. Sequence -> Fold (schematic)", ha="center", fontsize=9.5, fontweight="bold", color=BLUE)
    ax.add_patch(FancyArrowPatch((0.5, 0.62), (0.5, 0.46), arrowstyle="-|>", mutation_scale=14, color="#475569", lw=1.5))
    ax.add_patch(Circle((0.5, 0.27), 0.16, facecolor="#e6f2fa", edgecolor=BLUE, lw=1.8))
    ax.add_patch(Circle((0.57, 0.30), 0.065, facecolor="white", edgecolor=ORANGE, ls="--", lw=1.4))
    ax.text(0.5, 0.05, "Pocket forms after folding", ha="center", fontsize=8, color="#334155")

    # Panel 2: real computed 1IEP contacts (<=3.5 A)
    ax = axes[1]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.88, "B. Local 1IEP N/O Contacts <= 3.5 A", ha="center", fontsize=9.5, fontweight="bold", color=GREEN)
    contacts = [("N6 - ILE360(A) O", 2.67), ("N3 - THR315(A) OG1", 2.88), ("O0 - ASP381(A) N", 2.90),
                ("N1 - MET318(A) N", 2.90), ("N5 - GLU286(A) OE2", 3.00), ("N6 - HIS361(A) O", 3.19), ("N1 - MET318(A) O", 3.43)]
    for i, (lbl, dist) in enumerate(contacts):
        yy = 0.75 - i * 0.095
        ax.barh(yy, (dist / 3.8) * 0.55, height=0.055, left=0.40, color=GREEN, alpha=0.82)
        ax.text(0.38, yy, lbl, ha="right", va="center", fontsize=7.0, color="#0f172a")
        ax.text(0.41 + (dist / 3.8) * 0.55, yy, f"{dist:.2f}", ha="left", va="center", fontsize=6.8, color="#0f172a")
    ax.text(0.5, 0.05, "Computed from local 1iep_protein.pdb + .sdf", ha="center", fontsize=7.5, color="#334155")

    # Panel 3: pose != affinity (schematic)
    ax = axes[2]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.88, "C. Pose Recovery != Affinity (MOL-X)", ha="center", fontsize=9.5, fontweight="bold", color=VERM)
    ax.add_patch(FancyBboxPatch((0.10, 0.48), 0.80, 0.25, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor="#e6f7f2", edgecolor=GREEN, lw=1.4))
    ax.text(0.50, 0.605, "Redocking (< 2.0 A)\n4 of 5 local targets passed", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#064e3b")
    ax.add_patch(FancyBboxPatch((0.10, 0.14), 0.80, 0.25, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor="#fdeee6", edgecolor=VERM, lw=1.4))
    ax.text(0.50, 0.265, "Scoring Power (n = 24)\nr = -0.3337, p = 0.1111 (NS)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#7c2d12")
    ax.text(0.5, 0.05, "Geometrically close != strong binding", ha="center", fontsize=7.8, color="#334155")

    fig.tight_layout()
    fig.savefig(OUT / "F1_biology_ladder.png", dpi=300)
    plt.close(fig)


def make_f2():
    # Real RDKit molecules: acetic acid, acetate, acetone (keto), prop-1-en-2-ol (enol), L-alanine
    specs = [
        ("CC(=O)O", "Acetic acid\n(neutral, q=0)"),
        ("CC(=O)[O-]", "Acetate\n(ionized, q=-1)"),
        ("CC(=O)C", "Acetone\n(keto tautomer)"),
        ("C=C(O)C", "Prop-1-en-2-ol\n(enol tautomer)"),
        ("C[C@H](N)C(=O)O", "L-Alanine\n(chiral S-center)"),
    ]
    mols = [Chem.MolFromSmiles(s) for s, _ in specs]
    legs = [l for _, l in specs]
    img = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=(290, 260), legends=legs)
    img.save(str(OUT / "F2_molecule_ladder.png"))


def make_f3():
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.3))
    items = [
        ("1. Affinity Scorer (2D)", BLUE, "Input: Morgan FP (2048, r=2)\nOutput: pAff\n3D used? NO\nRF r=0.5669 (scaffold)"),
        ("2. SELFIES GRU VAE (2D)", GREEN, "Input: SELFIES tokens\nOutput: New SMILES\n3D used? NO\nFCD=13.50, Brenk=19.49%"),
        ("3. AutoDock Vina (3D)", VERM, "Input: PDBQT + ETKDGv3\nOutput: Pose + score\n3D used? YES\n4/5 <2 A; r=-0.33 (NS)"),
    ]
    for ax, (t, c, b) in zip(axes, items):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.05, 0.12), 0.90, 0.76, boxstyle="round,pad=0.02,rounding_size=0.04",
                                    facecolor="#f8fafc", edgecolor=c, lw=1.8))
        ax.text(0.5, 0.74, t, ha="center", va="center", fontsize=10, fontweight="bold", color=c)
        ax.text(0.5, 0.42, b, ha="center", va="center", fontsize=8.5, color="#1e293b", linespacing=1.45)
    fig.suptitle("Three Separated MOL-X Tasks (Success on One Does Not Prove Another)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "F3_three_tasks.png", dpi=300)
    plt.close(fig)


def make_f4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.4))
    for ax, title, c, msg in (
        (ax1, "Posterior Collapse (v1_collapsed)", VERM,
         "x -> Encoder -> q(z|x) ~= N(0, I)\nKL = 0.0100-0.0114 nats\nDecoder ignores z; uses local syntax only"),
        (ax2, "Mitigated Heuristic Criteria (v3 final)", GREEN,
         "x -> Encoder -> q(z|x) != N(0, I)\nKL = 8.1492 nats | acc gap = 0.0910\nDecoder uses z (but FCD worsened: 13.50)"),
    ):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.05, 0.12), 0.90, 0.76, boxstyle="round,pad=0.02,rounding_size=0.04",
                                    facecolor="#f8fafc", edgecolor=c, lw=1.8))
        ax.text(0.5, 0.74, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=c)
        ax.text(0.5, 0.42, msg, ha="center", va="center", fontsize=8.4, color="#1e293b", linespacing=1.48)
    fig.suptitle("VAE Posterior Collapse vs. Heuristic Mitigation (Schematic)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "F4_vae_collapse.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_f1(); make_f2(); make_f3(); make_f4()
    print("Wrote F1-F4 to docs/figures_v4/")
