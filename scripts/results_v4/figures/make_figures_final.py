"""
scripts/results_v4/figures/make_figures_final.py
Generates publication figures F-a through F-o (300 dpi PNG + vector PDF, DejaVu Sans 9-10 pt,
Okabe-Ito color-blind-safe palette, 8 cm / 16 cm widths) directly from saved JSON/CSV/PDB/SDF files.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, ChemicalFeatures, Draw
from rdkit import RDConfig
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent.parent
V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
V2_RES = ROOT / "scripts" / "results_v2"
V4_RES = ROOT / "scripts" / "results_v4"
OUT_DIR = V4_RES / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_BLACK = "#222222"
C_GREY = "#777777"

CM_TO_IN = 1.0 / 2.54


def save_fig(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {name} -> {OUT_DIR / name}.png/.pdf", flush=True)


def build_fa():
    sr = json.loads((V2_DATA / "split_report.json").read_text(encoding="utf-8"))
    sc = sr["stage_counts"]
    dr = sr["drop_reasons"]
    stages = [
        f"PDBbind v2020R1 index\n({sc['index_data_lines']:,})",
        f"Exact '=' operator\n({sc['after_exact_operator_filter']:,}; -{dr['non_exact_operator:<']+dr['non_exact_operator:~']+dr['non_exact_operator:<=']})",
        f"Non-covalent & complete\n({sc['after_comment_quality_filter']:,}; -{dr['comment_covalent']+dr['comment_incomplete_ligand_structure']})",
        f"Local folder on disk\n({sc['matched_folder_on_disk']:,}; -{dr['folder_not_found_in_general_set']:,})",
        f"RDKit sanitized SDF\n({sc['valid_sanitized_ligands']:,}; -{dr['rdkit_parse_or_sanitize_failed']})",
    ]
    vals = [
        sc["index_data_lines"],
        sc["after_exact_operator_filter"],
        sc["after_comment_quality_filter"],
        sc["matched_folder_on_disk"],
        sc["valid_sanitized_ligands"],
    ]
    fig, ax = plt.subplots(figsize=(16 * CM_TO_IN, 7.5 * CM_TO_IN))
    y = np.arange(len(stages))[::-1]
    ax.barh(y, vals, color=C_BLUE, alpha=0.88, height=0.58)
    for yi, v, lbl in zip(y, vals, stages):
        ax.text(v + 300, yi, lbl.replace("\n", " "), va="center", fontsize=8)
    ax.barh([-1.1], [sc["main_kd_ki_rows"]], color=C_GREEN, height=0.48, label=f"Main Kd/Ki ({sc['main_kd_ki_rows']:,})")
    ax.barh([-1.1], [sc["ic50_separate_rows"]], left=[sc["main_kd_ki_rows"]], color=C_AMBER, height=0.48, label=f"Separate IC50 ({sc['ic50_separate_rows']:,})")
    ax.text(sc["main_kd_ki_rows"] / 2, -1.1, f"Kd/Ki: {sc['main_kd_ki_rows']:,}", ha="center", va="center", color="white", fontweight="bold", fontsize=8)
    ax.text(sc["main_kd_ki_rows"] + sc["ic50_separate_rows"] / 2, -1.1, f"IC50: {sc['ic50_separate_rows']:,}", ha="center", va="center", color="black", fontweight="bold", fontsize=8)
    ax.set_yticks([])
    ax.set_xlim(0, 29500)
    ax.set_xlabel("Complexes (PDBbind v2020R1)")
    ax.set_title("Data Curation Funnel (split_report.json)")
    ax.legend(loc="lower right", frameon=False)
    save_fig(fig, "fig_fa_curation_funnel")


def build_fb():
    fig, ax = plt.subplots(figsize=(16 * CM_TO_IN, 6.2 * CM_TO_IN))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    # Layer A
    ax.add_patch(mpatches.FancyBboxPatch((0.3, 2.8), 9.4, 1.9, boxstyle="round,pad=0.12", fc="#F5F8FA", ec=C_ORANGE, lw=1.5))
    ax.text(0.5, 4.4, "Layer A: Interactive Web Application (Demo Only)", fontweight="bold", color=C_ORANGE, fontsize=9.5)
    for x, t in [(0.6, "React/Vite UI\n(7 pages)"), (3.1, "FastAPI Backend\n(/generate, /score)"), (5.7, "5-Feature MLP +\n30-SMILES Pool (DEMO)"), (8.1, "FDA Similarity\n(rdFingerprintGen)")]:
        ax.add_patch(mpatches.FancyBboxPatch((x, 3.05), 1.9, 1.05, boxstyle="round,pad=0.06", fc="white", ec=C_GREY, lw=1))
        ax.text(x + 0.95, 3.58, t, ha="center", va="center", fontsize=7.5)
    # Layer B
    ax.add_patch(mpatches.FancyBboxPatch((0.3, 0.3), 9.4, 2.0, boxstyle="round,pad=0.12", fc="#F4FAF7", ec=C_BLUE, lw=1.5))
    ax.text(0.5, 2.0, "Layer B: Standalone Research & Benchmarking Pipeline (All Paper Results)", fontweight="bold", color=C_BLUE, fontsize=9.5)
    for x, t in [(0.6, "PDBbind v2020R1\n9,960 Kd/Ki + 5,865 IC50"), (3.1, "Canonical Splits\nRandom / Scaffold / P30"), (5.7, "RF/MLP + Controls +\nSELFIES VAE / LSTMs"), (8.1, "Meeko + Vina 1.2.7\nCalcRMS + Scoring")]:
        ax.add_patch(mpatches.FancyBboxPatch((x, 0.55), 1.9, 1.05, boxstyle="round,pad=0.06", fc="white", ec=C_BLUE, lw=1))
        ax.text(x + 0.95, 1.08, t, ha="center", va="center", fontsize=7.5)
    ax.text(5.0, 2.55, "Strict Separation: Zero research claims originate from Layer A", ha="center", va="center", fontsize=8, style="italic", color=C_BLACK)
    save_fig(fig, "fig_fb_two_layer_arch")


def build_fc():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16 * CM_TO_IN, 6.0 * CM_TO_IN))
    ax1.axis("off")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6)
    ax1.set_title("(A) Protein Folding & Binding Pocket (Schematic)")
    # Amino acid chain
    xs = np.linspace(0.5, 3.0, 8)
    ys = 4.6 + 0.3 * np.sin(np.arange(8) * 1.3)
    ax1.plot(xs, ys, "-o", color=C_BLUE, lw=1.5, ms=5)
    ax1.text(1.75, 5.4, "1. Amino-acid chain", ha="center", fontsize=8)
    ax1.annotate("", xy=(4.0, 4.6), xytext=(3.2, 4.6), arrowprops=dict(arrowstyle="->", color=C_BLACK))
    # Folded protein with pocket
    theta = np.linspace(0, 2 * np.pi, 100)
    px = 6.8 + 2.2 * np.cos(theta)
    py = 3.0 + 2.0 * np.sin(theta)
    # indent pocket
    mask = (theta > -0.6) & (theta < 0.6)
    px[mask] = 6.8 + 1.1 * np.cos(theta[mask])
    ax1.fill(px, py, fc="#E8F1F8", ec=C_BLUE, lw=1.5)
    ax1.add_patch(mpatches.FancyBboxPatch((7.6, 2.65), 1.0, 0.7, boxstyle="round,pad=0.1", fc=C_ORANGE, ec=C_BLACK))
    ax1.text(8.1, 3.0, "Ligand", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax1.text(6.6, 3.0, "Folded\nprotein", ha="center", va="center", fontsize=8, color=C_BLUE)
    ax1.text(7.2, 0.5, "2. Tertiary pocket", ha="center", fontsize=8)

    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 6)
    ax2.set_title("(B) Five Non-Covalent Interaction Types (Schematic)")
    forces = [
        ("1. Hydrogen bond", "D-H ... A (<=3.5 A)", C_BLUE),
        ("2. Electrostatic / salt bridge", "(+) ... (-) charge", C_ORANGE),
        ("3. Hydrophobic packing", "Nonpolar contact", C_GREEN),
        ("4. Van der Waals", "Short-range steric", C_PURPLE),
        ("5. Pi-stacking", "Aromatic ring face/edge", C_AMBER),
    ]
    for i, (f, desc, col) in enumerate(forces):
        y = 4.9 - i * 1.05
        ax2.add_patch(mpatches.FancyBboxPatch((0.4, y - 0.3), 9.2, 0.75, boxstyle="round,pad=0.06", fc="#FAFAFA", ec=col, lw=1.2))
        ax2.text(0.7, y + 0.08, f, fontweight="bold", color=col, va="center", fontsize=8.5)
        ax2.text(9.3, y + 0.08, desc, ha="right", va="center", color=C_BLACK, fontsize=8)
    save_fig(fig, "fig_fc_background_schematic")


def build_fd():
    pdb_path = ROOT / "backend" / "app" / "data" / "pdbbind" / "general-set" / "2001-2010" / "1iep" / "1iep_protein.pdb"
    sdf_path = ROOT / "backend" / "app" / "data" / "pdbbind" / "general-set" / "2001-2010" / "1iep" / "1iep_ligand.sdf"
    lig = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=True)
    l_conf = lig.GetConformer()
    l_pos = np.array([list(l_conf.GetAtomPosition(i)) for i in range(lig.GetNumAtoms())])

    # RDKit donor/acceptor typing on ligand
    fdef = str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(fdef)
    lig_donors = set()
    lig_acceptors = set()
    for feat in factory.GetFeaturesForMol(lig):
        if feat.GetFamily() == "Donor":
            lig_donors.update(feat.GetAtomIds())
        elif feat.GetFamily() == "Acceptor":
            lig_acceptors.update(feat.GetAtomIds())

    # Parse chain A protein heavy atoms
    prot_atoms = []
    for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ATOM") and ln[21] == "A":
            aname = ln[12:16].strip()
            resn = ln[17:20].strip()
            resi = ln[22:26].strip()
            el = ln[76:78].strip() or aname[0]
            if el == "H":
                continue
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            prot_atoms.append((aname, resn, resi, el, np.array([x, y, z])))

    # Standard protein donor/acceptor atom names
    prot_donor_names = {"N", "ND1", "ND2", "NE", "NE1", "NE2", "NH1", "NH2", "NZ", "OG", "OG1", "OH", "SG"}
    prot_acc_names = {"O", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "ND1", "NE2", "SD"}

    contacts = []
    pocket_res = set()
    for i, lp in enumerate(l_pos):
        for aname, resn, resi, el, pp in prot_atoms:
            d = float(np.linalg.norm(lp - pp))
            if d <= 6.0:
                pocket_res.add((resn, resi))
            if d <= 3.5:
                is_ld = i in lig_donors
                is_la = i in lig_acceptors
                is_pd = (aname in prot_donor_names) or (aname == "N")
                is_pa = (aname in prot_acc_names) or (aname == "O")
                if (is_ld and is_pa) or (is_la and is_pd):
                    role = "Lig Donor -> Prot Acc" if (is_ld and is_pa) else "Lig Acc -> Prot Donor"
                    contacts.append({
                        "lig_atom_idx": i,
                        "lig_elem": lig.GetAtomWithIdx(i).GetSymbol(),
                        "prot_res": f"{resn}{resi}",
                        "prot_atom": aname,
                        "distance_A": round(d, 2),
                        "role": role,
                        "l_pos": lp.tolist(),
                        "p_pos": pp.tolist(),
                    })
    # Deduplicate keeping shortest per (lig_atom_idx, prot_res, prot_atom)
    contacts.sort(key=lambda c: c["distance_A"])
    (OUT_DIR / "1iep_contacts.json").write_text(json.dumps(contacts, indent=2), encoding="utf-8")

    # 3D plot
    fig = plt.figure(figsize=(16 * CM_TO_IN, 10.0 * CM_TO_IN))
    ax = fig.add_subplot(111, projection="3d")
    # Plot pocket residues within 6 A as light grey points/sticks
    p_coords = np.array([pp for _, resn, resi, _, pp in prot_atoms if (resn, resi) in pocket_res])
    ax.scatter(p_coords[:, 0], p_coords[:, 1], p_coords[:, 2], c="#CCCCCC", s=8, alpha=0.5, label="1IEP pocket (<6 A)")
    # Plot ligand bonds
    for b in lig.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ax.plot([l_pos[i, 0], l_pos[j, 0]], [l_pos[i, 1], l_pos[j, 1]], [l_pos[i, 2], l_pos[j, 2]], color=C_BLUE, lw=2.0)
    ax.scatter(l_pos[:, 0], l_pos[:, 1], l_pos[:, 2], c=C_BLUE, s=22, label="Imatinib (crystal)")
    # Plot donor-acceptor contacts <= 3.5 A
    labeled = set()
    for c in contacts[:8]:
        lp, pp = c["l_pos"], c["p_pos"]
        ax.plot([lp[0], pp[0]], [lp[1], pp[1]], [lp[2], pp[2]], "--", color=C_ORANGE, lw=1.4)
        ax.scatter([pp[0]], [pp[1]], [pp[2]], c=C_ORANGE, s=30)
        key = c["prot_res"]
        if key not in labeled:
            ax.text(pp[0], pp[1], pp[2] + 0.3, f"{c['prot_res']}:{c['prot_atom']} ({c['distance_A']} A)", fontsize=7.5, color=C_BLACK)
            labeled.add(key)
    ax.set_title("1IEP (ABL1 Kinase + Imatinib): Pocket (<6 A) & Polar Contacts (<=3.5 A)")
    ax.set_xlabel("X (A)")
    ax.set_ylabel("Y (A)")
    ax.set_zlabel("Z (A)")
    ax.legend(loc="upper left", frameon=False)
    save_fig(fig, "fig_fd_1iep_3d")


def build_fe():
    mols = [
        Chem.MolFromSmiles("CC(=O)O"),
        Chem.MolFromSmiles("CC(=O)[O-]"),
        Chem.MolFromSmiles("CC(=O)CC(=O)C"),
        Chem.MolFromSmiles("CC(=O)C=C(O)C"),
        Chem.MolFromSmiles("C[C@@H](N)C(=O)O"),
        Chem.MolFromSmiles("CC(=O)[O-].[Na+]"),
    ]
    legends = [
        "Acetic acid (neutral)",
        "Acetate (deprotonated, -1)",
        "Keto tautomer",
        "Enol tautomer",
        "L-Alanine (S-chiral)",
        "Sodium acetate (salt)",
    ]
    img = Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(320, 220), legends=legends)
    fig, ax = plt.subplots(figsize=(16 * CM_TO_IN, 9.5 * CM_TO_IN))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title("Representative Chemical State Variations Handled by Standardization")
    save_fig(fig, "fig_fe_rdkit_chemistry")


def build_ff():
    fig, ax = plt.subplots(figsize=(16 * CM_TO_IN, 5.2 * CM_TO_IN))
    paff = np.array([3, 6, 9, 12])
    kd_lbl = ["1 mM", "1 uM", "1 nM", "1 pM"]
    dg = -1.364 * paff  # RT ln(10) at 298 K ~ 1.364 kcal/mol per pAff unit
    ax.hlines(0, 2.5, 12.8, color=C_BLACK, lw=2)
    for p, kl, d in zip(paff, kd_lbl, dg):
        ax.vlines(p, -0.25, 0.25, color=C_BLUE, lw=2)
        ax.text(p, 0.35, f"pAff = {p}\n({kl})", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_BLUE)
        ax.text(p, -0.35, f"dG ~ {d:.1f} kcal/mol", ha="center", va="top", fontsize=7.5, color=C_GREY)
    # 1 pAff unit = 10-fold
    ax.annotate("", xy=(7, 0.08), xytext=(6, 0.08), arrowprops=dict(arrowstyle="<->", color=C_GREEN, lw=1.8))
    ax.text(6.5, 0.14, "1 unit = 10x", ha="center", color=C_GREEN, fontsize=8, fontweight="bold")
    # RMSE 1.54 = ~34.7-fold
    ax.annotate("", xy=(9 + 1.5407, -0.10), xytext=(9, -0.10), arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.8))
    ax.text(9 + 0.77, -0.22, "RMSE 1.54 = ~34.7x", ha="center", color=C_ORANGE, fontsize=8, fontweight="bold")
    ax.set_xlim(2.2, 13.0)
    ax.set_ylim(-0.85, 0.95)
    ax.axis("off")
    ax.set_title("Logarithmic Binding Affinity Scale (pAff = -log10 Kd/Ki at 298 K)")
    save_fig(fig, "fig_ff_paff_ruler")


def build_fg():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(V4_RES))
    import train_scorer_v2 as ts2
    import exp4_rfscore_baseline as exp4

    sp8 = json.loads((V4_RES / "exp8_splits.json").read_text(encoding="utf-8"))
    df = pd.concat([pd.read_csv(V2_DATA / "train.csv"), pd.read_csv(V2_DATA / "val.csv"), pd.read_csv(V2_DATA / "test.csv")], ignore_index=True)
    pid_to_idx = {pid: i for i, pid in enumerate(df["pdb_id"])}
    X_lig = ts2.featurize_smiles(df["smiles"].tolist())
    X_poc = np.vstack([(exp4.extract_rfscore_features(pid)[0] if exp4.extract_rfscore_features(pid)[0] is not None else np.zeros(36, dtype=np.float32)) for pid in df["pdb_id"]])
    X_comb = np.hstack([X_lig, X_poc])
    y = df["pAff"].to_numpy(dtype=np.float32)

    s42 = sp8["manifests_pdb_id"]["scaffold"]["42"]
    tr = np.array([pid_to_idx[p] for p in s42["train"] + s42["val"]], dtype=int)
    te = np.array([pid_to_idx[p] for p in s42["test"]], dtype=int)
    rf_params = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "random_state": 0, "n_jobs": 4}
    p_lig = RandomForestRegressor(**rf_params).fit(X_lig[tr], y[tr]).predict(X_lig[te])
    p_comb = RandomForestRegressor(**rf_params).fit(X_comb[tr], y[tr]).predict(X_comb[te])
    y_te = y[te]

    fig, axes = plt.subplots(1, 2, figsize=(16 * CM_TO_IN, 7.2 * CM_TO_IN), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.22)
    for ax, pred, title in [
        (axes[0], p_lig, "(A) Ligand-Only RF (Seed 42)"),
        (axes[1], p_comb, "(B) Combined RF (Seed 42)"),
    ]:
        r = pearsonr(y_te, pred)[0]
        rmse = math.sqrt(np.mean((y_te - pred) ** 2))
        hb = ax.hexbin(y_te, pred, gridsize=28, cmap="viridis", mincnt=1)
        ax.plot([1, 14], [1, 14], "--", color=C_ORANGE, lw=1.2)
        ax.set_title(f"{title}\nr = {r:.3f}, RMSE = {rmse:.3f}")
        ax.set_xlabel("Experimental pAff")
        ax.set_xlim(1, 13.5)
        ax.set_ylim(1, 13.5)
    axes[0].set_ylabel("Predicted pAff")
    fig.colorbar(hb, ax=axes, shrink=0.82, label="Test complex count")
    save_fig(fig, "fig_fg_pred_vs_exp_scatter")


def build_fh():
    d = json.loads((V4_RES / "exp10_affinity_controls.json").read_text(encoding="utf-8"))
    models = ["combined_rf", "pocket_only_rf", "ligand_only_rf", "ligand_only_mlp", "size_only_rf", "target_identity_baseline", "shuffled_pocket_rf"]
    labels = ["Combined RF", "Pocket RF", "Ligand RF", "Ligand MLP", "Size RF", "Target ID", "Shuffled"]
    splits = [("random", "(A) Random"), ("scaffold", "(B) Scaffold"), ("protein30", "(C) Protein30")]
    fig, axes = plt.subplots(1, 3, figsize=(16 * CM_TO_IN, 6.8 * CM_TO_IN), sharey=True)
    for ax, (sp, stitle) in zip(axes, splits):
        data = [[v["mean"]["pearson_r"] for v in d["splits"][sp][m]["per_split_seed"].values()] for m in models]
        bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.55)
        for patch in bp["boxes"]:
            patch.set_facecolor("#DCEAF7")
            patch.set_edgecolor(C_BLUE)
        for i, ys in enumerate(data, 1):
            ax.scatter([i] * len(ys), ys, color=C_ORANGE, s=18, zorder=3)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.5)
        ax.set_title(stitle)
        ax.axhline(0, color=C_GREY, lw=0.8, ls=":")
    axes[0].set_ylabel("Test Pearson r (5 split seeds)")
    save_fig(fig, "fig_fh_split_seed_spread")


def build_fi():
    d10 = json.loads((V4_RES / "exp10_affinity_controls.json").read_text(encoding="utf-8"))
    d17 = json.loads((V4_RES / "exp17_controls.json").read_text(encoding="utf-8"))
    c3 = json.loads((V4_RES / "checks_c1_c2_c3_c5.json").read_text(encoding="utf-8"))["C3"]

    def from_exp10(sp, m):
        lo, hi = d10["splits"][sp][m]["seed42_cluster_bootstrap_95ci"]["delta_r_vs_lig_95ci"]
        dr = d10["splits"][sp][m]["per_split_seed"]["42"]["mean"]["pearson_r"] - d10["splits"][sp]["ligand_only_rf"]["per_split_seed"]["42"]["mean"]["pearson_r"]
        return {"delta_r": dr, "ci_low": lo, "ci_high": hi}

    def from_exp17_size(sp):
        s = d17["splits"][sp]["size_vs_ligand_paired_seed42"]
        lo, hi = s["cluster_bootstrap_95ci"]
        return {"delta_r": s["seed42_size_minus_ligand_delta_r"], "ci_low": lo, "ci_high": hi}

    comps = [
        ("Combined - Ligand RF", lambda sp: from_exp10(sp, "combined_rf")),
        ("Pocket - Ligand RF", lambda sp: from_exp10(sp, "pocket_only_rf")),
        ("Size - Ligand RF", from_exp17_size),
        ("Comp - Pocket RF", lambda sp: c3[sp]["comp_minus_poc"]),
        ("Combined - Comp RF", lambda sp: c3[sp]["comb_minus_comp"]),
    ]

    fig, ax = plt.subplots(figsize=(16 * CM_TO_IN, 7.5 * CM_TO_IN))
    splits = [("random", C_BLUE, 0.22), ("scaffold", C_GREEN, 0.0), ("protein30", C_ORANGE, -0.22)]
    for i, (cname, fn) in enumerate(comps):
        for sp, col, off in splits:
            ci = fn(sp)
            dr = ci["delta_r"] if "delta_r" in ci else ci["delta"]
            lo = ci["ci_low"]
            hi = ci["ci_high"]
            y = len(comps) - 1 - i + off
            ax.errorbar(dr, y, xerr=[[dr - lo], [hi - dr]], fmt="o", color=col, capsize=3, ms=5, label=sp if i == 0 else None)
    ax.axvline(0, color=C_BLACK, ls="--", lw=1)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([c[0] for c in reversed(comps)])
    ax.set_xlabel("Paired Delta Pearson r (Seed 42, 95% Cluster-Bootstrap CI)")
    ax.set_title("Paired Model Comparisons Across Canonical Splits")
    ax.legend(frameon=False, loc="lower right")
    save_fig(fig, "fig_fi_forest_delta_r")


def build_fj():
    d9 = json.loads((V4_RES / "exp9_protein30.json").read_text(encoding="utf-8"))
    cpath = V4_RES / "exp9_protein30_clusters.json"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16 * CM_TO_IN, 6.2 * CM_TO_IN))
    if cpath.exists():
        cmap = json.loads(cpath.read_text(encoding="utf-8"))
        from collections import Counter
        sizes = list(Counter(cmap.values()).values())
        ax1.hist(sizes, bins=30, color=C_BLUE, edgecolor="white")
        ax1.set_yscale("log")
        ax1.set_xlabel("Complexes per Protein30 Cluster")
        ax1.set_ylabel("Cluster Count (log)")
        ax1.set_title(f"(A) Cluster Sizes (n={d9['clustering_stats']['n_clusters']:,})")
    seeds = [str(s) for s in d9["seeds"]]
    smi_ov = [d9["overlaps_by_seed"][s]["train_test_unique_smiles_overlap"] for s in seeds]
    scaf_ov = [d9["overlaps_by_seed"][s]["train_test_unique_nonempty_scaffold_overlap"] for s in seeds]
    x = np.arange(len(seeds))
    ax2.bar(x - 0.18, smi_ov, width=0.35, color=C_ORANGE, label="SMILES overlap")
    ax2.bar(x + 0.18, scaf_ov, width=0.35, color=C_GREEN, label="Scaffold overlap")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Seed {s}" for s in seeds])
    ax2.set_ylabel("Train-Test Overlap Count")
    ax2.set_title("(B) Residual Ligand Overlap in Protein30 (0 Cluster Overlap)")
    ax2.legend(frameon=False)
    save_fig(fig, "fig_fj_protein30_clusters")


def build_fk():
    rcfg = json.loads((ROOT / "backend" / "app" / "data" / "receptors" / "receptors_config.json").read_text(encoding="utf-8"))["receptors"]
    rep = json.loads((V4_RES / "exp1r_docking_repair.json").read_text(encoding="utf-8"))["results"]
    rep_map = {r["pdb_id"]: r["rmsd_angstrom"] for r in rep}
    targets = ["1X70", "1IEP", "2B8L", "1HVR"]
    fig, axes = plt.subplots(2, 2, figsize=(16 * CM_TO_IN, 12 * CM_TO_IN), subplot_kw={"projection": "3d"})
    for ax, pid in zip(axes.flat, targets):
        crys = Chem.MolFromMolFile(str(ROOT / rcfg[pid]["ligand_box_source"]), removeHs=True, sanitize=True)
        pose_sdf = V4_RES / "docking_poses" / f"{pid}_mode1.sdf"
        if not pose_sdf.exists():
            ax.text(0.5, 0.5, 0.5, f"{pid}\nexh=32 timed out (>600s)\nexh=8 CalcRMS = {rep_map[pid]:.2f} A", ha="center", va="center", fontsize=8)
            ax.set_title(f"{pid} (exh=32 timeout; exh=8 = {rep_map[pid]:.2f} A)")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            continue
        dock = Chem.MolFromMolFile(str(pose_sdf), removeHs=True, sanitize=True)
        cp = crys.GetConformer().GetPositions()
        dp = dock.GetConformer().GetPositions()
        for b in crys.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            ax.plot([cp[i, 0], cp[j, 0]], [cp[i, 1], cp[j, 1]], [cp[i, 2], cp[j, 2]], color=C_GREY, lw=1.8, alpha=0.8)
        for b in dock.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            ax.plot([dp[i, 0], dp[j, 0]], [dp[i, 1], dp[j, 1]], [dp[i, 2], dp[j, 2]], color=C_ORANGE, lw=1.6)
        ax.set_title(f"{pid} (Repaired CalcRMS = {rep_map[pid]:.2f} A)")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.suptitle("Crystal (grey) vs. Vina Mode-1 Pose (orange); 6LU7 excluded (covalent)", fontsize=9.5)
    save_fig(fig, "fig_fk_pose_overlays")


def build_fl():
    rows = [json.loads(ln) for ln in (V4_RES / "exp11_docked_checkpoints.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ok = [r for r in rows if r.get("status") == "ok"]
    df_all = pd.concat([pd.read_csv(V2_DATA / "train.csv"), pd.read_csv(V2_DATA / "val.csv"), pd.read_csv(V2_DATA / "test.csv")], ignore_index=True)
    smi_map = dict(zip(df_all["pdb_id"], df_all["smiles"]))
    vs = np.array([r["vina_score"] for r in ok])
    yp = np.array([r["pAff"] for r in ok])
    ha = np.array([Chem.MolFromSmiles(smi_map[r["pdb_id"]]).GetNumHeavyAtoms() for r in ok])
    d17 = json.loads((V4_RES / "exp17_controls.json").read_text(encoding="utf-8"))["exp11_vina_size_controlled"]
    fig, ax = plt.subplots(figsize=(8 * CM_TO_IN, 6.8 * CM_TO_IN))
    sc = ax.scatter(vs, yp, c=ha, cmap="viridis", s=24, alpha=0.85)
    m, b = np.polyfit(vs, yp, 1)
    xs = np.linspace(vs.min(), vs.max(), 50)
    ax.plot(xs, m * xs + b, "--", color=C_ORANGE, lw=1.5)
    ax.set_xlabel("Vina Score (kcal/mol)")
    ax.set_ylabel("Experimental pAff")
    ax.set_title(f"Vina vs. pAff (n={len(ok)})\nr={d17['unconditional_vina_vs_pAff_r']:.3f}, partial r|HA={d17['partial_vina_vs_pAff_given_ha']['pearson_r']:.3f}")
    fig.colorbar(sc, ax=ax, label="Heavy atoms")
    save_fig(fig, "fig_fl_vina_vs_paff")


def build_fm():
    d12 = json.loads((V4_RES / "exp12_vae_2x2.json").read_text(encoding="utf-8"))["cells"]
    fig, ax = plt.subplots(figsize=(8 * CM_TO_IN, 6.8 * CM_TO_IN))
    styles = [
        ("fb0.0_wd0.0", "fb=0.0, wd=0.0", C_GREY, "o"),
        ("fb0.0_wd0.5", "fb=0.0, wd=0.5", C_ORANGE, "s"),
        ("fb0.15_wd0.0", "fb=0.15, wd=0.0", C_GREEN, "^"),
        ("fb0.15_wd0.5_reused_v3_final", "fb=0.15, wd=0.5 (v3)", C_BLUE, "D"),
    ]
    for key, lbl, col, mk in styles:
        cell = d12[key]
        if "per_seed" in cell:
            kls = [s["raw_kl"] for s in cell["per_seed"]]
            fcds = [s["fcd"] for s in cell["per_seed"]]
            ax.scatter(kls, fcds, color=col, marker=mk, s=45, label=lbl)
        else:
            ax.scatter([cell["summary_mean_std"]["raw_kl"]["mean"]], [cell["summary_mean_std"]["fcd"]["mean"]], color=col, marker=mk, s=55, label=lbl)
    ax.set_xlabel("Raw KL Divergence (nats)")
    ax.set_ylabel("FCD (lower = closer to train)")
    ax.set_title("2x2 VAE Ablation: KL vs. FCD")
    ax.legend(frameon=False, fontsize=7.5)
    save_fig(fig, "fig_fm_kl_vs_fcd")


def build_fn():
    sm = json.loads((V2_RES / "standard_metrics.json").read_text(encoding="utf-8"))["models"]
    g3 = json.loads((V2_RES / "generator_v3.json").read_text(encoding="utf-8"))["results"]
    e13 = json.loads((V4_RES / "exp13_smiles_lstm.json").read_text(encoding="utf-8"))["summary_mean_std"]
    e16 = json.loads((V4_RES / "exp16_selfies_lstm.json").read_text(encoding="utf-8"))["summary_mean_std"]
    names = ["Train (ref)", "SMILES-LSTM", "SELFIES-LSTM", "STONED-style", "VAE v3 final"]
    qeds = [
        g3["baseline_train_subsample_reference_only"]["mean_qed"],
        e13["mean_qed"]["mean"],
        e16["mean_qed"]["mean"],
        g3["baseline_stoned_mutation"]["summary_mean_std"]["mean_qed"]["mean"],
        g3["selfies_gru_vae_v3"]["summary_mean_std"]["mean_qed"]["mean"],
    ]
    sas = [
        g3["baseline_train_subsample_reference_only"]["mean_sa"],
        e13["mean_sa"]["mean"],
        e16["mean_sa"]["mean"],
        g3["baseline_stoned_mutation"]["summary_mean_std"]["mean_sa"]["mean"],
        g3["selfies_gru_vae_v3"]["summary_mean_std"]["mean_sa"]["mean"],
    ]
    fcds = [0.0, e13["fcd"]["mean"], e16["fcd"]["mean"], sm["stoned_style_baseline"]["summary_mean_std"]["fcd"]["mean"], sm["vae_v3_final"]["summary_mean_std"]["fcd"]["mean"]]
    brenks = [sm["train_reference"]["pass_rates"]["brenk_clean"] * 100, e13["brenk_clean"]["mean"] * 100, e16["brenk_clean"]["mean"] * 100, sm["stoned_style_baseline"]["summary_mean_std"]["pass_rates"]["brenk_clean"]["mean"] * 100, sm["vae_v3_final"]["summary_mean_std"]["pass_rates"]["brenk_clean"]["mean"] * 100]

    fig, axes = plt.subplots(2, 2, figsize=(16 * CM_TO_IN, 9.0 * CM_TO_IN))
    cols = [C_GREY, C_GREEN, C_SKY, C_AMBER, C_BLUE]
    for ax, vals, title in [
        (axes[0, 0], qeds, "(A) Mean QED (higher = more drug-like)"),
        (axes[0, 1], sas, "(B) Mean SA Score (lower = easier)"),
        (axes[1, 0], fcds, "(C) FCD vs. Train (lower = better match)"),
        (axes[1, 1], brenks, "(D) Brenk Clean % (higher = fewer alerts)"),
    ]:
        x = np.arange(len(names))
        ax.bar(x, vals, color=cols)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=7.5)
        ax.set_title(title)
    save_fig(fig, "fig_fn_gen_summary")


def build_fo():
    d15 = json.loads((V4_RES / "exp15_goal_directed.json").read_text(encoding="utf-8"))
    c5 = json.loads((V4_RES / "checks_c1_c2_c3_c5.json").read_text(encoding="utf-8"))["C5"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16 * CM_TO_IN, 6.5 * CM_TO_IN))
    methods = [("random_train", "Random train", C_GREY), ("stoned_search", "STONED-style", C_AMBER), ("graphga_style", "GraphGA-style", C_GREEN), ("vae_latent_es", "VAE latent ES", C_BLUE)]
    for m, lbl, col in methods:
        curves = [s["curve_500"] for s in d15["per_seed"][m]]
        xs = [(i + 1) * 500 for i in range(len(curves[0]))]
        ys = np.mean(curves, axis=0)
        ax1.plot(xs, ys, color=col, lw=1.8, label=lbl)
    ax1.set_xlabel("Oracle Calls")
    ax1.set_ylabel("Top-100 Mean Objective")
    ax1.set_title("(A) Optimization Trajectory")
    ax1.legend(frameon=False, fontsize=7.5)

    x = np.arange(len(methods))
    all_m = [c5[m]["summary"]["top100_all_mean"] for m, _, _ in methods]
    nov_m = [c5[m]["summary"]["top100_novel_only_mean"] or 0.0 for m, _, _ in methods]
    ax2.bar(x - 0.18, all_m, width=0.35, color=C_BLUE, label="All top-100")
    ax2.bar(x + 0.18, nov_m, width=0.35, color=C_ORANGE, label="Novel (not in train)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in methods], rotation=20, ha="right", fontsize=7.5)
    ax2.set_ylabel("Top-100 Mean Objective")
    ax2.set_ylim(0, 10.5)
    ax2.set_title("(B) All vs. Novel-Only Top-100 (C5)")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    save_fig(fig, "fig_fo_goal_directed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only-fk", action="store_true")
    p.add_argument("--from-fi", action="store_true")
    p.add_argument("--from-fn", action="store_true")
    args = p.parse_args()
    if args.only_fk:
        build_fk()
        return
    if args.from_fn:
        for fn in [build_fn, build_fo]:
            fn()
        return
    if args.from_fi:
        for fn in [build_fi, build_fj, build_fl, build_fm, build_fn, build_fo]:
            fn()
        return
    for fn in [build_fa, build_fb, build_fc, build_fd, build_fe, build_ff, build_fg, build_fh, build_fi, build_fj, build_fl, build_fm, build_fn, build_fo]:
        fn()


if __name__ == "__main__":
    main()
