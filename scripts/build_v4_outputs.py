"""Build supplementary_tables.xlsx (Table S1 + S2-S6) and MOL-X_manuscript_v4.docx (with line numbers & embedded figures)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "MOL-X_manuscript_v4.md"
XLSX_PATH = ROOT / "supplementary_tables.xlsx"
DOCX_PATH = ROOT / "MOL-X_manuscript_v4.docx"

RES_V2 = ROOT / "scripts" / "results_v2"
RES_V3 = ROOT / "scripts" / "results_v3"
DATA_V2 = ROOT / "backend" / "app" / "data" / "processed_v2"


def flatten_json_numbers(path: Path, label: str):
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = []

    def walk(obj, prefix=""):
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            rows.append((prefix, obj, label))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{prefix}[{i}]")

    walk(d)
    return rows


def build_xlsx():
    # Table S1: curated traceability index from all primary JSON outputs
    s1_rows = []
    sources = [
        (DATA_V2 / "split_report.json", "backend/app/data/processed_v2/split_report.json"),
        (RES_V2 / "scorer.json", "scripts/results_v2/scorer.json"),
        (RES_V2 / "learning_curve.json", "scripts/results_v2/learning_curve.json"),
        (RES_V2 / "statistical_analysis_v2.json", "scripts/results_v2/statistical_analysis_v2.json"),
        (RES_V2 / "generator_v3.json", "scripts/results_v2/generator_v3.json"),
        (RES_V2 / "v1_collapsed" / "generator.json", "scripts/results_v2/v1_collapsed/generator.json"),
        (RES_V2 / "v3a_partial" / "v3a_diagnostics.json", "scripts/results_v2/v3a_partial/v3a_diagnostics.json"),
        (RES_V2 / "interpolation_v3.json", "scripts/results_v2/interpolation_v3.json"),
        (RES_V2 / "standard_metrics.json", "scripts/results_v2/standard_metrics.json"),
        (RES_V2 / "redocking.json", "scripts/results_v2/redocking.json"),
        (RES_V2 / "scoring_power.json", "scripts/results_v2/scoring_power.json"),
        (RES_V3 / "split_comparison.json", "scripts/results_v3/split_comparison.json"),
        (RES_V3 / "standardized" / "standardization_report.json", "scripts/results_v3/standardized/standardization_report.json"),
        (RES_V3 / "standardized" / "scorer.json", "scripts/results_v3/standardized/scorer.json"),
        (RES_V3 / "standardized" / "generator_v3.json", "scripts/results_v3/standardized/generator_v3.json"),
        (RES_V3 / "standardized" / "standard_metrics.json", "scripts/results_v3/standardized/standard_metrics.json"),
    ]
    for p, lbl in sources:
        if p.exists():
            # Keep compact non-history entries for clean Excel readability
            for k, v, s in flatten_json_numbers(p, lbl):
                if ".history[" in k or ".tuning_log" in k:
                    continue
                s1_rows.append({"metric_key": k, "value": v, "source_file": s})

    s1_df = pd.DataFrame(s1_rows)

    # Extra summary sheets
    e1 = json.loads((RES_V3 / "split_comparison.json").read_text(encoding="utf-8"))
    s2_rows = []
    for sp_name, sp_val in e1["splits"].items():
        for mdl in ("random_forest", "ligand_only_mlp"):
            ts = sp_val[mdl]["test_summary"]
            s2_rows.append({
                "split": sp_name, "model": mdl,
                "train": sp_val["counts"]["train"], "val": sp_val["counts"]["val"], "test": sp_val["counts"]["test"],
                "smiles_overlap": sp_val["train_test_overlap"]["unique_smiles_overlap"],
                "scaffold_overlap": sp_val["train_test_overlap"]["unique_nonempty_scaffold_overlap"],
                "pearson_r_mean": ts["pearson_r"]["mean"], "pearson_r_std": ts["pearson_r"]["std"],
                "spearman_rho_mean": ts["spearman_rho"]["mean"], "rmse_mean": ts["rmse"]["mean"], "mae_mean": ts["mae"]["mean"],
            })
    s2_df = pd.DataFrame(s2_rows)

    st = json.loads((RES_V3 / "standardized" / "standardization_report.json").read_text(encoding="utf-8"))
    s3_df = pd.DataFrame([
        {"cohort": "main_kd_ki", "input": st["main_kd_ki"]["n_input_rows"], "changed": st["main_kd_ki"]["n_smiles_changed"],
         "nonzero_q_before": st["main_kd_ki"]["nonzero_charge_before"], "nonzero_q_after": st["main_kd_ki"]["nonzero_charge_after"],
         "val_to_train": st["main_kd_ki"]["moved_to_train_for_zero_overlap"]["val_to_train"],
         "test_to_train": st["main_kd_ki"]["moved_to_train_for_zero_overlap"]["test_to_train"],
         "train_after": st["main_kd_ki"]["new_split_sizes"]["train"], "val_after": st["main_kd_ki"]["new_split_sizes"]["val"],
         "test_after": st["main_kd_ki"]["new_split_sizes"]["test"]},
        {"cohort": "generator_smiles", "input": st["generator_smiles"]["n_input"], "changed": st["generator_smiles"]["n_smiles_changed"],
         "nonzero_q_before": "N/A", "nonzero_q_after": "N/A",
         "val_to_train": st["generator_smiles"]["moved_to_train_for_zero_overlap"]["val_to_train"],
         "test_to_train": st["generator_smiles"]["moved_to_train_for_zero_overlap"]["test_to_train"],
         "train_after": st["generator_smiles"]["new_counts_by_split"]["train"], "val_after": st["generator_smiles"]["new_counts_by_split"]["val"],
         "test_after": st["generator_smiles"]["new_counts_by_split"]["test"]},
    ])

    v1 = json.loads((RES_V2 / "v1_collapsed" / "generator.json").read_text(encoding="utf-8"))
    v3a = json.loads((RES_V2 / "v3a_partial" / "v3a_diagnostics.json").read_text(encoding="utf-8"))
    v3f = json.loads((RES_V2 / "generator_v3.json").read_text(encoding="utf-8"))
    s4_df = pd.DataFrame([
        {"variant": "v1_collapsed", "raw_kl": "0.0100-0.0114", "z_vs_prior_gap": "not measured",
         "validity": v1["results"]["selfies_gru_vae"]["summary_mean_std"]["validity"]["mean"],
         "uniqueness": v1["results"]["selfies_gru_vae"]["summary_mean_std"]["uniqueness"]["mean"],
         "qed": v1["results"]["selfies_gru_vae"]["summary_mean_std"]["mean_qed"]["mean"],
         "sa": v1["results"]["selfies_gru_vae"]["summary_mean_std"]["mean_sa"]["mean"], "criteria_met": "not met"},
        {"variant": "v3a_partial", "raw_kl": v3a["raw_kl_unweighted_500_train_mols"],
         "z_vs_prior_gap": v3a["latent_usage_check"]["acc_gap_encoded_minus_prior"],
         "validity": 0.9997, "uniqueness": 0.9916, "qed": 0.4010, "sa": 4.8523, "criteria_met": "not met"},
        {"variant": "v3_final", "raw_kl": v3f["collapse_diagnostic"]["mean_final_raw_kl_unweighted"],
         "z_vs_prior_gap": v3f["collapse_diagnostic"]["mean_z_vs_prior_acc_gap"],
         "validity": v3f["results"]["selfies_gru_vae_v3"]["summary_mean_std"]["validity"]["mean"],
         "uniqueness": v3f["results"]["selfies_gru_vae_v3"]["summary_mean_std"]["uniqueness"]["mean"],
         "qed": v3f["results"]["selfies_gru_vae_v3"]["summary_mean_std"]["mean_qed"]["mean"],
         "sa": v3f["results"]["selfies_gru_vae_v3"]["summary_mean_std"]["mean_sa"]["mean"], "criteria_met": "met"},
    ])

    rd = json.loads((RES_V2 / "redocking.json").read_text(encoding="utf-8"))["results"]
    s5_df = pd.DataFrame(rd)

    sp = json.loads((RES_V2 / "scoring_power.json").read_text(encoding="utf-8"))
    s6_df = pd.DataFrame(sp["results"])

    with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as writer:
        s1_df.to_excel(writer, sheet_name="Table_S1_Traceability", index=False)
        s2_df.to_excel(writer, sheet_name="Table_S2_SplitComparison", index=False)
        s3_df.to_excel(writer, sheet_name="Table_S3_Standardization", index=False)
        s4_df.to_excel(writer, sheet_name="Table_S4_CollapseAblation", index=False)
        s5_df.to_excel(writer, sheet_name="Table_S5_Redocking", index=False)
        s6_df.to_excel(writer, sheet_name="Table_S6_ScoringPower", index=False)
    print(f"Wrote {XLSX_PATH} (Table S1 rows={len(s1_df)})")


def enable_line_numbers(section):
    sectPr = section._sectPr
    ln = sectPr.find(qn("w:lnNumType"))
    if ln is None:
        ln = OxmlElement("w:lnNumType")
        sectPr.append(ln)
    ln.set(qn("w:countBy"), "1")
    ln.set(qn("w:restart"), "continuous")


def strip_md_inline(s: str) -> str:
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = s.replace("`", "")
    return s


def build_docx():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    enable_line_numbers(doc.sections[0])

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code = False
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if stripped.startswith("```"):
            in_code = not in_code
            i += 1
            continue
        if in_code:
            p = doc.add_paragraph()
            r = p.add_run(raw)
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
            i += 1
            continue
        if not stripped or stripped == "---":
            i += 1
            continue

        # Image line
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            img_path = ROOT / m_img.group(2)
            if img_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(img_path), width=Inches(6.2))
            i += 1
            continue

        # Table block
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows_data = []
            for idx_t, tl in enumerate(tbl_lines):
                if idx_t == 1 and re.match(r"^\|[\s:\-|]+\|$", tl):
                    continue
                cells = [strip_md_inline(c.strip()) for c in tl.strip("|").split("|")]
                rows_data.append(cells)
            if rows_data:
                ncols = max(len(r) for r in rows_data)
                t = doc.add_table(rows=len(rows_data), cols=ncols)
                t.style = "Table Grid"
                for ri, rdata in enumerate(rows_data):
                    for ci, val in enumerate(rdata):
                        cell = t.cell(ri, ci)
                        cell.text = val
                        for para in cell.paragraphs:
                            for run in para.runs:
                                run.font.size = Pt(8.0)
                                if ri == 0:
                                    run.bold = True
            continue

        # Headings
        if stripped.startswith("# "):
            doc.add_heading(strip_md_inline(stripped[2:]), level=0)
        elif stripped.startswith("## "):
            doc.add_heading(strip_md_inline(stripped[3:]), level=1)
        elif stripped.startswith("### "):
            doc.add_heading(strip_md_inline(stripped[4:]), level=2)
        elif stripped.startswith("- "):
            doc.add_paragraph(strip_md_inline(stripped[2:]), style="List Bullet")
        else:
            p = doc.add_paragraph(strip_md_inline(stripped))
            if stripped.startswith("*Figure ") or stripped.startswith("*Table "):
                for run in p.runs:
                    run.italic = True
                    run.font.size = Pt(9.0)
        i += 1

    doc.save(DOCX_PATH)
    print(f"Wrote {DOCX_PATH} (continuous line numbers ON)")


if __name__ == "__main__":
    build_xlsx()
    build_docx()
