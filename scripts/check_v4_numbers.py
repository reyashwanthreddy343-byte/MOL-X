"""Verify all <!-- [file.json] --> tagged numbers, Part D Effectiveness Map, and question-heading count (>= 10) in MOL-X_manuscript_v4.md."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT = ROOT / "MOL-X_manuscript_v4.md"
SEARCH_DIRS = [
    ROOT / "scripts" / "results_v2",
    ROOT / "scripts" / "results_v3",
    ROOT / "backend" / "app" / "data" / "processed_v2",
]

TAG_RE = re.compile(r"`([^`]+)`\s*<!--\s*\[([^\]]+)\]\s*-->")
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]?\d+)?", re.IGNORECASE)


def load_json_numbers(rel_name: str, cache: Dict[str, List[float]]) -> Tuple[bool, List[float]]:
    if rel_name in cache:
        return True, cache[rel_name]
    for base in SEARCH_DIRS:
        cand = base / rel_name
        if cand.exists():
            data = json.loads(cand.read_text(encoding="utf-8"))
            nums: List[float] = []

            def walk(obj):
                if isinstance(obj, bool):
                    return
                if isinstance(obj, (int, float)):
                    nums.append(float(obj))
                elif isinstance(obj, dict):
                    for v in obj.values():
                        walk(v)
                elif isinstance(obj, list):
                    for v in obj:
                        walk(v)

            walk(data)
            cache[rel_name] = nums
            return True, nums
    return False, []


def decimals_in_token(tok: str) -> int:
    clean = tok.replace(",", "").lower()
    if "e" in clean:
        mant, _ = clean.split("e", 1)
        return len(mant.split(".", 1)[1]) if "." in mant else 0
    return len(clean.split(".", 1)[1]) if "." in clean else 0


def matches_any(val: float, raw_tok: str, json_nums: List[float]) -> bool:
    clean = raw_tok.replace(",", "").lower()
    if "e" in clean:
        rel_tol = max(abs(val) * 0.005, 1e-40)
        return any(abs(v - val) <= rel_tol for v in json_nums)
    dec = decimals_in_token(raw_tok)
    tol = 0.51 * (10.0 ** (-dec))
    return any(abs(v - val) <= tol or abs(v * 100.0 - val) <= tol for v in json_nums)


def main() -> None:
    text = MANUSCRIPT.read_text(encoding="utf-8")
    cache: Dict[str, List[float]] = {}
    total_tags = total_nums = matched = 0
    mismatches: List[Tuple[int, str, str, str]] = []
    missing_files: Set[str] = set()

    for line_no, line in enumerate(text.splitlines(), start=1):
        for m in TAG_RE.finditer(line):
            total_tags += 1
            span, src = m.group(1), m.group(2).strip()
            ok, nums = load_json_numbers(src, cache)
            if not ok:
                missing_files.add(src)
                mismatches.append((line_no, src, span, "SOURCE FILE NOT FOUND"))
                continue
            for tok in NUM_RE.findall(span):
                val = float(tok.replace(",", ""))
                total_nums += 1
                if matches_any(val, tok, nums):
                    matched += 1
                else:
                    mismatches.append((line_no, src, span, tok))

    q_headings = re.findall(r"^#{2,4}\s+Q\d+\..*$", text, re.M)
    has_part_d = "### 6.3 Part D — Effectiveness Map" in text
    has_3d_row = "| **3D structure used?** | **no** | **no** | **yes (pose + score only)** |" in text

    print(f"Tags checked: {total_tags} | Numbers checked: {total_nums} | Matched: {matched} | Mismatches: {len(mismatches)}")
    print(f"(d) Question headings (Q#): {len(q_headings)} (target >= 10) | Part D table: {has_part_d} | 3D row in tasks table: {has_3d_row}")
    if missing_files:
        print(f"Missing files: {sorted(missing_files)}")
    if mismatches or len(q_headings) < 10 or not has_part_d or not has_3d_row:
        for line_no, src, span, bad in mismatches:
            print(f"  L{line_no} [{src}] span=`{span}` -> unmatched `{bad}`")
        sys.exit(1)
    print("OK: All v4 patch checks passed.")


if __name__ == "__main__":
    main()
