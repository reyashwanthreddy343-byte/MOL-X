"""Generate figures_v4/ (300 dpi PNG + SVG, colour-blind-safe Okabe-Ito palette)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_V2 = ROOT / "scripts" / "results_v2"
RES_V3 = ROOT / "scripts" / "results_v3"

# Okabe-Ito colour-blind-safe palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#94A3B8"


def save_both(fig, stem: str):
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.svg")
    plt.close(fig)


def box(ax, x, y, w, h, title, body, fc="#f8fafc", ec="#334155", tc="#0f172a", fs=8.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.025",
                                linewidth=1.4, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tc)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs, color="#334155", linespacing=1.28)


def arr(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, linewidth=1.4, color="#475569"))


def fig1_complex_to_inputs():
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Complex cartoon
    ax.add_patch(FancyBboxPatch((0.02, 0.24), 0.19, 0.54, boxstyle="round,pad=0.015,rounding_size=0.035",
                                linewidth=1.5, edgecolor=BLUE, facecolor="#e6f2fa"))
    ax.text(0.115, 0.71, "3D Complex", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLUE)
    ax.add_patch(Circle((0.115, 0.48), 0.08, facecolor="#ffffff", edgecolor=BLUE, linestyle="--", linewidth=1.3))
    ax.add_patch(Circle((0.115, 0.48), 0.04, facecolor=ORANGE, edgecolor="#7c4a00", linewidth=1.2))
    ax.text(0.115, 0.48, "L", ha="center", va="center", fontsize=9, fontweight="bold", color="#3b2300")
    ax.text(0.115, 0.31, "Protein pocket\n+ ligand (PDBbind)", ha="center", va="center", fontsize=7.6, color="#1e293b")

    arr(ax, 0.22, 0.51, 0.265, 0.51)
    box(ax, 0.27, 0.26, 0.19, 0.50, "Affinity Label",
        "Exact '=' Kd or Ki\n(IC50 kept separate;\ninequalities dropped)\npAff = -log10(M)",
        fc="#fef3c7", ec=ORANGE, tc="#7c4a00")

    # Branch to 2D vs 3D inputs
    arr(ax, 0.47, 0.58, 0.525, 0.71)
    arr(ax, 0.47, 0.44, 0.525, 0.29)

    box(ax, 0.53, 0.53, 0.22, 0.36, "2D Ligand Inputs",
        "Canonical SMILES -> SELFIES\nMorgan FP (2048-bit, r=2)\nBemis-Murcko scaffold\n(NO pocket coordinates)",
        fc="#e6f7f2", ec=GREEN, tc="#064e3b")
    box(ax, 0.53, 0.11, 0.22, 0.36, "3D Structural Inputs",
        "meeko receptor PDBQT\nFresh ETKDGv3 conformer\nCo-crystal bounding box\n(waters/cofactors stripped)",
        fc="#fdeee6", ec=VERM, tc="#7c2d12")

    arr(ax, 0.76, 0.71, 0.805, 0.71)
    arr(ax, 0.76, 0.29, 0.805, 0.29)

    box(ax, 0.81, 0.53, 0.17, 0.36, "2D Tasks",
        "RF / MLP pAff\nSELFIES GRU VAE\nSTONED-style\nFCD, SNN, Brenk",
        fc="#f3e8ff", ec=PURPLE, tc="#581c87")
    box(ax, 0.81, 0.11, 0.17, 0.36, "3D Tasks",
        "AutoDock Vina\nRedocking RMSD\nScoring power\n(non-covalent)",
        fc="#e0f2fe", ec=BLUE, tc="#0c4a6e")

    ax.set_title("From Experimental Protein-Ligand Complex to Separated 2D and 3D Computational Inputs",
                 fontsize=11, fontweight="bold", pad=8)
    save_both(fig, "fig1_complex_to_inputs")


def fig2_split_leakage_schematic():
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
    specs = [
        ("Random Row Split", VERM,
         "Rows shuffled freely.\nSame ligand & scaffold\nappear in Train and Test.",
         [(BLUE, "S1 / P1"), (ORANGE, "S1 / P2"), (BLUE, "S2 / P1"), (GREEN, "S3 / P3")],
         [(ORANGE, "S1 / P3"), (BLUE, "S2 / P2")]),
        ("Bemis-Murcko Scaffold Split", GREEN,
         "Whole ring scaffolds kept\nin one split. Zero SMILES\nor scaffold overlap.",
         [(BLUE, "S1 / P1"), (BLUE, "S1 / P2"), (ORANGE, "S2 / P1"), (ORANGE, "S2 / P2")],
         [(GREEN, "S3 / P3"), (GREEN, "S3 / P4")]),
        ("Protein-Cluster Proxy Split", BLUE,
         "Grouped by SEQRES 3-mer\nJaccard >= 0.15. Some\nSMILES overlap remains.",
         [(BLUE, "S1 / P1"), (ORANGE, "S2 / P1"), (BLUE, "S1 / P1'"), (SKY, "S4 / P2")],
         [(GREEN, "S3 / P3"), (ORANGE, "S2 / P3")]),
    ]
    for ax, (title, ec, desc, tr_items, te_items) in zip(axes, specs):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.03, 0.05), 0.94, 0.90, boxstyle="round,pad=0.02,rounding_size=0.04",
                                    linewidth=1.5, edgecolor=ec, facecolor="#f8fafc"))
        ax.text(0.50, 0.88, title, ha="center", va="center", fontsize=10, fontweight="bold", color=ec)
        ax.text(0.50, 0.72, desc, ha="center", va="center", fontsize=7.8, color="#334155")

        ax.text(0.28, 0.56, "TRAIN", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")
        for i, (col, lbl) in enumerate(tr_items):
            yy = 0.45 - i * 0.095
            ax.add_patch(FancyBboxPatch((0.10, yy - 0.032), 0.36, 0.064, boxstyle="round,pad=0.005,rounding_size=0.015",
                                        facecolor=col, edgecolor="none", alpha=0.88))
            ax.text(0.28, yy, lbl, ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")

        ax.text(0.72, 0.56, "TEST", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")
        for i, (col, lbl) in enumerate(te_items):
            yy = 0.45 - i * 0.095
            ax.add_patch(FancyBboxPatch((0.54, yy - 0.032), 0.36, 0.064, boxstyle="round,pad=0.005,rounding_size=0.015",
                                        facecolor=col, edgecolor="none", alpha=0.88))
            ax.text(0.72, yy, lbl, ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        ax.plot([0.50, 0.50], [0.10, 0.59], linestyle="--", color="#94a3b8", linewidth=1.1)

    fig.suptitle("Data-Splitting Strategies and Leakage Channels (S = Scaffold, P = Protein)",
                 fontsize=11.5, fontweight="bold", y=0.98)
    save_both(fig, "fig2_split_leakage_schematic")


def fig3_split_comparison():
    d = json.loads((RES_V3 / "split_comparison.json").read_text(encoding="utf-8"))["splits"]
    labels = ["Random row", "Murcko scaffold", "Protein-cluster\nproxy (3-mer J>=0.15)"]
    keys = ["random_row", "murcko_scaffold", "protein_cluster_3mer_jaccard"]
    x = np.arange(len(labels))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, met, ylab in ((ax1, "pearson_r", "Test Pearson r"), (ax2, "rmse", "Test RMSE (pAff units)")):
        rf_m = [d[k]["random_forest"]["test_summary"][met]["mean"] for k in keys]
        rf_s = [d[k]["random_forest"]["test_summary"][met]["std"] for k in keys]
        ml_m = [d[k]["ligand_only_mlp"]["test_summary"][met]["mean"] for k in keys]
        ml_s = [d[k]["ligand_only_mlp"]["test_summary"][met]["std"] for k in keys]
        ax.bar(x - w / 2, rf_m, w, yerr=rf_s, capsize=4, color=BLUE, label="RandomForest")
        ax.bar(x + w / 2, ml_m, w, yerr=ml_s, capsize=4, color=ORANGE, label="Ligand-only MLP")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel(ylab)
        ax.set_title(f"{ylab} Across Splits (5 seeds)")
        ax.legend(fontsize=8)
    save_both(fig, "fig3_split_comparison")


def fig4_collapse_ablation():
    v1 = json.loads((RES_V2 / "v1_collapsed" / "generator.json").read_text(encoding="utf-8"))
    v3a = json.loads((RES_V2 / "v3a_partial" / "v3a_diagnostics.json").read_text(encoding="utf-8"))
    v3f = json.loads((RES_V2 / "generator_v3.json").read_text(encoding="utf-8"))
    labels = ["v1_collapsed\n(3 seeds)", "v3a_partial\n(seed 0)", "v3 final\n(3 seeds)"]
    kls = [
        float(np.mean([l["final_kl_loss"] for l in v1["training"]["per_seed_logs"]])),
        float(v3a["raw_kl_unweighted_500_train_mols"]),
        float(v3f["collapse_diagnostic"]["mean_final_raw_kl_unweighted"]),
    ]
    gaps = [0.0, float(v3a["latent_usage_check"]["acc_gap_encoded_minus_prior"]),
            float(v3f["collapse_diagnostic"]["mean_z_vs_prior_acc_gap"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
    ax1.bar(labels, kls, color=[VERM, ORANGE, GREEN])
    ax1.axhline(0.5, linestyle="--", color="black", linewidth=1, label="Heuristic KL threshold (0.5)")
    ax1.set_ylabel("Unweighted Raw KL (nats)")
    ax1.set_title("KL Divergence Across VAE Variants")
    ax1.legend(fontsize=8)
    ax2.bar(labels, gaps, color=[GREY, ORANGE, GREEN])
    ax2.axhline(0.05, linestyle="--", color="black", linewidth=1, label="Heuristic gap threshold (0.05)")
    ax2.set_ylabel("Encoded minus Prior Accuracy Gap")
    ax2.set_title("Latent-Usage Gap (v1 not measured)")
    ax2.legend(fontsize=8)
    save_both(fig, "fig4_collapse_ablation")


def fig5_scorer_learning_curve():
    lc = json.loads((RES_V2 / "learning_curve.json").read_text(encoding="utf-8"))["results"]
    fracs = [25, 50, 100]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for mdl, lbl, col in (("random_forest", "RandomForest", BLUE),
                          ("pocket_conditioned_mlp_ligand_only", "Ligand-only MLP", ORANGE)):
        r_m = [lc[mdl][f"{f}pct"]["summary"]["pearson_r"]["mean"] for f in fracs]
        r_s = [lc[mdl][f"{f}pct"]["summary"]["pearson_r"]["std"] for f in fracs]
        e_m = [lc[mdl][f"{f}pct"]["summary"]["rmse"]["mean"] for f in fracs]
        e_s = [lc[mdl][f"{f}pct"]["summary"]["rmse"]["std"] for f in fracs]
        ax1.errorbar(fracs, r_m, yerr=r_s, marker="o", capsize=4, color=col, label=lbl)
        ax2.errorbar(fracs, e_m, yerr=e_s, marker="o", capsize=4, color=col, label=lbl)
    ax1.set_xlabel("Training-set fraction (%)")
    ax1.set_ylabel("Test Pearson r")
    ax1.set_xticks(fracs)
    ax1.set_title("Scaffold-Split Pearson r Learning Curve")
    ax1.legend(fontsize=8)
    ax2.set_xlabel("Training-set fraction (%)")
    ax2.set_ylabel("Test RMSE (pAff units)")
    ax2.set_xticks(fracs)
    ax2.set_title("Scaffold-Split RMSE Learning Curve")
    ax2.legend(fontsize=8)
    save_both(fig, "fig5_scorer_learning_curve")


def fig6_redocking_rmsd():
    rd = json.loads((RES_V2 / "redocking.json").read_text(encoding="utf-8"))["results"]
    pdbs = [r["pdb_id"] for r in rd]
    rmsds = [r["element_aware_hungarian_rmsd_angstrom"] for r in rd]
    cols = [GREEN if v < 2.0 else VERM for v in rmsds]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar(pdbs, rmsds, color=cols)
    ax.axhline(2.0, linestyle="--", color="black", linewidth=1, label="2.0 Å threshold")
    for b, v in zip(bars, rmsds):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f} Å", ha="center", va="bottom", fontsize=8.2)
    ax.set_ylabel("Element-aware Hungarian RMSD (Å)")
    ax.set_title("Fresh-Conformer Native Redocking RMSD (AutoDock Vina v1.2.7)")
    ax.legend(fontsize=8)
    save_both(fig, "fig6_redocking_rmsd")


def copy_existing_pngs():
    for name in ("property_distributions.png", "chemical_space_tsne.png", "interpolation_example.png"):
        src = ROOT / "docs" / "figures" / name
        if src.exists():
            shutil.copy2(src, OUT_DIR / name)


if __name__ == "__main__":
    fig1_complex_to_inputs()
    fig2_split_leakage_schematic()
    fig3_split_comparison()
    fig4_collapse_ablation()
    fig5_scorer_learning_curve()
    fig6_redocking_rmsd()
    copy_existing_pngs()
    print("Generated figures_v4/:", sorted(p.name for p in OUT_DIR.iterdir()))
