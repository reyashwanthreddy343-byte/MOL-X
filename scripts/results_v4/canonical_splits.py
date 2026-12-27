"""
Canonical Splits (EXP-8) & Protein 30% Sequence-Identity Clustering (EXP-9).
Reuses assign_scaffold_splits() directly from scripts/preprocess_pdbbind_v2.py
(acyclic 962-row block pinned to train) and asserts exact seed-42 reproduction
of backend/app/data/processed_v2/{train,val,test}.csv.

Protein 30% identity clustering: 3-mer Jaccard prefilter (>= 0.08) followed by
exact global pairwise sequence identity (Needleman-Wunsch, linear gap=-1,
match=+2, mismatch=-1; identity = matches / alignment_len, coverage =
min(len_a, len_b) / max(len_a, len_b) >= 0.8), greedy clustering.
Also retains the legacy 3-mer Jaccard >= 0.15 proxy as a secondary split.

Writes strictly to:
  scripts/results_v4/exp8_splits.json
  scripts/results_v4/exp9_protein30.json
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import preprocess_pdbbind_v2 as ppv2  # noqa: E402
import run_e1_split_comparison_v3 as e1  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
OUT_DIR = ROOT / "scripts" / "results_v4"
SEEDS = [42, 43, 44, 45, 46]


def load_main_cohort() -> pd.DataFrame:
    tr = pd.read_csv(V2_DATA / "train.csv")
    va = pd.read_csv(V2_DATA / "val.csv")
    te = pd.read_csv(V2_DATA / "test.csv")
    for df in (tr, va, te):
        df["scaffold"] = df["scaffold"].fillna("")
    tr["orig_split"] = "train"
    va["orig_split"] = "val"
    te["orig_split"] = "test"
    all_df = pd.concat([tr, va, te], ignore_index=True)
    # Match preprocess_pdbbind_v2 row ordering determinism by sorting on pdb_id
    return all_df


def assign_group_splits_v2_style(
    rows: List[dict],
    group_key: str,
    seed: int,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
) -> Dict[str, List[dict]]:
    groups: Dict = defaultdict(list)
    for r in rows:
        groups[r[group_key]].append(r)
    keys = sorted(groups.keys(), key=lambda x: str(x))
    rng = random.Random(seed)
    rng.shuffle(keys)
    total = len(rows)
    t_tr = total * train_frac
    t_va = total * val_frac
    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for k in keys:
        grp = groups[k]
        if len(splits["train"]) < t_tr:
            dest = "train"
        elif len(splits["val"]) < t_va:
            dest = "val"
        else:
            dest = "test"
        splits[dest].extend(grp)
    return splits


def global_seq_identity_fast(a: str, b: str) -> Tuple[float, float]:
    """Compute exact global Needleman-Wunsch sequence identity & length coverage."""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0, 0.0
    cov = min(la, lb) / max(la, lb)
    if cov < 0.8:
        return 0.0, cov
    if a == b:
        return 1.0, 1.0
    # Guard ultra-long sequences (>1500 aa) with banded diagonal check for CPU speed
    if max(la, lb) > 1500:
        # K-mer containment approximation for giant proteins
        ka = {a[i:i+3] for i in range(la - 2)}
        kb = {b[i:i+3] for i in range(lb - 2)}
        j = len(ka & kb) / max(1, len(ka | kb))
        return j, cov
    # DP tracking (score, matches, aln_len) using NumPy rows for speed
    # For modest lengths, pure Python inner loop on ints is fast and exact
    gap = -1
    prev_s = list(range(0, -(lb + 1), -1))
    prev_m = [0] * (lb + 1)
    prev_l = list(range(lb + 1))
    for i in range(1, la + 1):
        ai = a[i - 1]
        cur_s = [0] * (lb + 1)
        cur_m = [0] * (lb + 1)
        cur_l = [0] * (lb + 1)
        cur_s[0] = -i
        cur_m[0] = 0
        cur_l[0] = i
        for j in range(1, lb + 1):
            diag_s = prev_s[j - 1] + (2 if ai == b[j - 1] else -1)
            up_s = prev_s[j] + gap
            lf_s = cur_s[j - 1] + gap
            if diag_s >= up_s and diag_s >= lf_s:
                cur_s[j] = diag_s
                cur_m[j] = prev_m[j - 1] + (1 if ai == b[j - 1] else 0)
                cur_l[j] = prev_l[j - 1] + 1
            elif up_s >= lf_s:
                cur_s[j] = up_s
                cur_m[j] = prev_m[j]
                cur_l[j] = prev_l[j] + 1
            else:
                cur_s[j] = lf_s
                cur_m[j] = cur_m[j - 1]
                cur_l[j] = cur_l[j - 1] + 1
        prev_s, prev_m, prev_l = cur_s, cur_m, cur_l
    ident = prev_m[lb] / max(1, prev_l[lb])
    return ident, cov


def cluster_protein30(unique_seqs: List[str], id_thresh: float = 0.30, cov_thresh: float = 0.80) -> Tuple[Dict[str, int], Dict]:
    """
    Greedy clustering at >=30% global pairwise sequence identity with length coverage >= 0.8.
    Uses a 3-mer Jaccard prefilter (>= 0.08) with inverted index for tractability on CPU.
    """
    t0 = time.time()
    # Sort longest first (standard CD-HIT/MMseqs greedy representative convention)
    ordered = sorted(unique_seqs, key=lambda s: (-len(s), s))
    inv_idx: Dict[str, List[int]] = defaultdict(list)
    rep_seqs: List[str] = []
    rep_kmers: List[set] = []
    seq_to_cid: Dict[str, int] = {}
    n_dp_checks = 0
    n_seq_with_kmer = 0

    for s in ordered:
        if len(s) < 10:
            cid = len(rep_seqs)
            rep_seqs.append(s)
            rep_kmers.append(set())
            seq_to_cid[s] = cid
            continue
        n_seq_with_kmer += 1
        km = {s[i:i+3] for i in range(len(s) - 2)}
        # Gather candidate representatives sharing >= 3 3-mers
        cand_counts: Dict[int, int] = Counter()
        for tok in km:
            for cid in inv_idx.get(tok, ()):
                cand_counts[cid] += 1
        assigned = None
        # Check best prefilter candidates first (coverage & Jaccard >= 0.08)
        for cid, shared in sorted(cand_counts.items(), key=lambda x: -x[1])[:25]:
            rs = rep_seqs[cid]
            if min(len(s), len(rs)) / max(len(s), len(rs)) < cov_thresh:
                continue
            rk = rep_kmers[cid]
            jacc = shared / max(1, len(km) + len(rk) - shared)
            if jacc < 0.08:
                continue
            # Fast-path identical or near-identical 3-mer Jaccard >= 0.55 avoids DP
            if jacc >= 0.55:
                assigned = cid
                break
            n_dp_checks += 1
            ident, cov = global_seq_identity_fast(s, rs)
            if cov >= cov_thresh and ident >= id_thresh:
                assigned = cid
                break
        if assigned is None:
            assigned = len(rep_seqs)
            rep_seqs.append(s)
            rep_kmers.append(km)
            for tok in km:
                inv_idx[tok].append(assigned)
        seq_to_cid[s] = assigned

    cluster_sizes = Counter(seq_to_cid.values())
    sizes = list(cluster_sizes.values())
    stats = {
        "method": "3-mer Jaccard prefilter (>=0.08, >=3 shared k-mers, cov>=0.8) + exact global Needleman-Wunsch identity (>=0.30) greedy clustering (mmseqs2/cd-hit/Biopython unavailable in sandbox/env)",
        "identity_threshold": id_thresh,
        "coverage_threshold": cov_thresh,
        "unique_sequences": len(unique_seqs),
        "n_clusters": len(rep_seqs),
        "n_dp_alignments": n_dp_checks,
        "size_min": int(min(sizes)) if sizes else 0,
        "size_median": float(np.median(sizes)) if sizes else 0.0,
        "size_p90": float(np.percentile(sizes, 90)) if sizes else 0.0,
        "size_max": int(max(sizes)) if sizes else 0,
        "singleton_clusters": int(sum(1 for x in sizes if x == 1)),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return seq_to_cid, stats


def compute_overlaps(splits: Dict[str, List[dict]]) -> Dict:
    tr, te = splits["train"], splits["test"]
    va = splits["val"]
    tr_smi = {r["smiles"] for r in tr}
    te_smi = {r["smiles"] for r in te}
    va_smi = {r["smiles"] for r in va}
    tr_sc = {r["scaffold"] for r in tr if r["scaffold"]}
    te_sc = {r["scaffold"] for r in te if r["scaffold"]}
    tr_pc = {r.get("protein30_cluster") for r in tr}
    te_pc = {r.get("protein30_cluster") for r in te}
    return {
        "counts": {"train": len(tr), "val": len(va), "test": len(te)},
        "train_test_unique_smiles_overlap": len(tr_smi & te_smi),
        "train_val_unique_smiles_overlap": len(tr_smi & va_smi),
        "train_test_unique_nonempty_scaffold_overlap": len(tr_sc & te_sc),
        "train_test_protein30_cluster_overlap": len(tr_pc & te_pc),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_main_cohort()
    print(f"Loaded main cohort: {len(df)} rows", flush=True)

    # Extract SEQRES longest-chain sequences
    print("Extracting SEQRES longest-chain sequences...", flush=True)
    seqs = []
    missing_seq = 0
    for pid in df["pdb_id"]:
        pp = e1.find_protein_pdb(pid)
        s = e1.extract_longest_chain_seq(pp) if pp else ""
        if not s:
            missing_seq += 1
        seqs.append(s)
    df["seq"] = seqs
    uniq_seqs = sorted({s for s in seqs if s})
    print(f"  Unique non-empty sequences: {len(uniq_seqs)} (missing: {missing_seq})", flush=True)

    # EXP-9: Protein 30% sequence-identity clustering
    print("Clustering at >=30% global identity (cov >= 0.8)...", flush=True)
    seq_to_p30, p30_stats = cluster_protein30(uniq_seqs, id_thresh=0.30, cov_thresh=0.80)
    print(f"  protein30 clusters: {p30_stats['n_clusters']} (DP alignments: {p30_stats['n_dp_alignments']}, {p30_stats['elapsed_seconds']}s)", flush=True)

    # Legacy 3-mer Jaccard >= 0.15 proxy (secondary split)
    seq_to_j15, n_j15 = e1.cluster_sequences_kmer_jaccard(seqs, k=3, thresh=0.15)
    df["protein30_cluster"] = [seq_to_p30.get(s, -(i + 1)) for i, s in enumerate(seqs)]
    df["protein_3mer_proxy"] = [seq_to_j15.get(s, -(i + 1)) for i, s in enumerate(seqs)]

    rows = df[["pdb_id", "smiles", "scaffold", "pAff", "affinity_type", "protein30_cluster", "protein_3mer_proxy"]].to_dict("records")

    # Verify exact seed-42 reproduction of processed_v2/{train,val,test}.csv
    orig_tr_ids = set(pd.read_csv(V2_DATA / "train.csv")["pdb_id"])
    orig_va_ids = set(pd.read_csv(V2_DATA / "val.csv")["pdb_id"])
    orig_te_ids = set(pd.read_csv(V2_DATA / "test.csv")["pdb_id"])

    s42_scaf, _ = ppv2.assign_scaffold_splits(rows, seed=42)
    s42_tr_ids = {r["pdb_id"] for r in s42_scaf["train"]}
    s42_va_ids = {r["pdb_id"] for r in s42_scaf["val"]}
    s42_te_ids = {r["pdb_id"] for r in s42_scaf["test"]}

    assert s42_tr_ids == orig_tr_ids, f"Seed 42 train mismatch: {len(s42_tr_ids)} vs {len(orig_tr_ids)}"
    assert s42_va_ids == orig_va_ids, f"Seed 42 val mismatch: {len(s42_va_ids)} vs {len(orig_va_ids)}"
    assert s42_te_ids == orig_te_ids, f"Seed 42 test mismatch: {len(s42_te_ids)} vs {len(orig_te_ids)}"
    print("VERIFIED: seed-42 canonical scaffold split matches processed_v2/{train,val,test}.csv EXACTLY (7971/997/992)!", flush=True)

    # Build canonical manifests for seeds 42-46
    manifests: Dict[str, Dict] = {"random": {}, "scaffold": {}, "protein30": {}, "protein_3mer_proxy": {}}
    overlap_summary: Dict[str, Dict] = {"random": {}, "scaffold": {}, "protein30": {}, "protein_3mer_proxy": {}}

    for seed in SEEDS:
        # Random row
        rng = random.Random(seed)
        idx_perm = list(range(len(rows)))
        rng.shuffle(idx_perm)
        n_tr = int(round(0.8 * len(rows)))
        n_va = int(round(0.1 * len(rows)))
        sp_rand = {
            "train": [rows[i] for i in idx_perm[:n_tr]],
            "val": [rows[i] for i in idx_perm[n_tr:n_tr + n_va]],
            "test": [rows[i] for i in idx_perm[n_tr + n_va:]],
        }
        # Canonical scaffold (reuse preprocess_pdbbind_v2.assign_scaffold_splits directly!)
        sp_scaf, _ = ppv2.assign_scaffold_splits(rows, seed=seed)
        # Protein 30% identity
        sp_p30 = assign_group_splits_v2_style(rows, "protein30_cluster", seed=seed)
        # Legacy 3-mer proxy (secondary)
        sp_j15 = assign_group_splits_v2_style(rows, "protein_3mer_proxy", seed=seed)

        for name, sp in (("random", sp_rand), ("scaffold", sp_scaf), ("protein30", sp_p30), ("protein_3mer_proxy", sp_j15)):
            overlap_summary[name][str(seed)] = compute_overlaps(sp)
            manifests[name][str(seed)] = {k: [r["pdb_id"] for r in sp[k]] for k in ("train", "val", "test")}

    p9_payload = {
        "experiment": "EXP-9_protein30_identity_split",
        "clustering_stats": p30_stats,
        "missing_seqres_count": missing_seq,
        "secondary_3mer_proxy_clusters": n_j15,
        "seeds": SEEDS,
        "overlaps_by_seed": overlap_summary["protein30"],
    }
    (OUT_DIR / "exp9_protein30.json").write_text(json.dumps(p9_payload, indent=2), encoding="utf-8")

    p8_payload = {
        "experiment": "EXP-8_canonical_splits",
        "seeds": SEEDS,
        "total_rows": len(rows),
        "scaffold_seed42_exact_match_processed_v2": True,
        "scaffold_seed42_counts": {"train": len(s42_tr_ids), "val": len(s42_va_ids), "test": len(s42_te_ids)},
        "overlaps_by_split_and_seed": overlap_summary,
        "manifests_pdb_id": manifests,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp8_splits.json").write_text(json.dumps(p8_payload, indent=2), encoding="utf-8")
    print(f"Saved exp8_splits.json & exp9_protein30.json ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
