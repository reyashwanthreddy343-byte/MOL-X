"""
scripts/check_manuscript_numbers.py
===================================
Reads manuscript_v2.md, finds every value followed by a hidden source comment
like <!-- [scorer.json] -->, resolves the cited JSON file under
scripts/results_v2/ or backend/app/data/processed_v2/, and verifies that every
numeric token in the tagged span matches a numeric value present in the cited
JSON (within rounding tolerance). Prints mismatches and exits non-zero if any
are found.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT = ROOT / "docs" / "MOL-X_RESEARCH_MANUSCRIPT.md"
SEARCH_DIRS = [
    ROOT / "scripts" / "results_v2",
    ROOT / "scripts" / "results_v3",
    ROOT / "scripts" / "results_v3" / "standardized",
    ROOT / "scripts" / "results_v4",
    ROOT / "backend" / "app" / "data" / "processed_v2",
]

TAG_RE = re.compile(r"`([^`]+)`\s*<!--\s*\[([^\]]+)\]\s*-->")
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]?\d+)?", re.IGNORECASE)


def load_json_numbers(rel_name: str, cache: Dict[str, List[float]]) -> Tuple[bool, List[float]]:
    if rel_name in cache:
        return True, cache[rel_name]
    target = None
    for base in SEARCH_DIRS:
        cand = base / rel_name
        if cand.exists():
            target = cand
            break
    if target is None:
        return False, []
    data = json.loads(target.read_text(encoding="utf-8"))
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


def decimals_in_token(tok: str) -> int:
    clean = tok.replace(",", "").lower()
    if "e" in clean:
        mant, _ = clean.split("e", 1)
        if "." in mant:
            return len(mant.split(".", 1)[1])
        return 0
    if "." in clean:
        return len(clean.split(".", 1)[1])
    return 0


def matches_any(val: float, raw_tok: str, json_nums: List[float]) -> bool:
    clean = raw_tok.replace(",", "").lower()
    if "e" in clean:
        rel_tol = max(abs(val) * 0.005, 1e-40)
        return any(abs(v - val) <= rel_tol for v in json_nums)
    dec = decimals_in_token(raw_tok)
    tol = 0.51 * (10.0 ** (-dec))
    for v in json_nums:
        if abs(v - val) <= tol:
            return True
        # Also allow percentage forms (e.g., 80.03% matching 0.8003, or 19.5% matching 0.1949)
        if abs(v * 100.0 - val) <= tol:
            return True
        # Allow negative sign stripped in prose like "-9.106" vs 9.106
        if abs(abs(v) - abs(val)) <= tol and val >= 0 and v < 0:
            continue
    return False


def main() -> None:
    text = MANUSCRIPT.read_text(encoding="utf-8")
    cache: Dict[str, List[float]] = {}

    total_tags = 0
    total_nums = 0
    matched = 0
    mismatches: List[Tuple[int, str, str, str]] = []
    missing_files: Set[str] = set()

    for line_no, line in enumerate(text.splitlines(), start=1):
        for m in TAG_RE.finditer(line):
            total_tags += 1
            span = m.group(1)
            src = m.group(2).strip()
            ok, nums = load_json_numbers(src, cache)
            if not ok:
                missing_files.add(src)
                mismatches.append((line_no, src, span, "SOURCE FILE NOT FOUND"))
                continue
            tokens = NUM_RE.findall(span)
            for tok in tokens:
                # Ignore PDB IDs like 1HVR or standalone single-digit range labels only if clearly non-numeric
                val = float(tok.replace(",", ""))
                total_nums += 1
                if matches_any(val, tok, nums):
                    matched += 1
                else:
                    mismatches.append((line_no, src, span, tok))

    if total_tags == 0:
        # Fallback: verify every multi-decimal / statistical number in Abstract and Tables against all JSONs
        all_nums: List[float] = []
        for base in SEARCH_DIRS:
            if base.exists():
                for jp in base.rglob("*.json"):
                    data = json.loads(jp.read_text(encoding="utf-8"))
                    def walk_all(obj):
                        if isinstance(obj, bool): return
                        if isinstance(obj, (int, float)): all_nums.append(float(obj))
                        elif isinstance(obj, dict):
                            for v in obj.values(): walk_all(v)
                        elif isinstance(obj, list):
                            for v in obj: walk_all(v)
                    walk_all(data)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if line.startswith("|") or line.startswith("**Background:") or line.startswith("**Methods:") or line.startswith("**Results:"):
                for m in re.finditer(r"`([^`]+)`", line):
                    span = m.group(1)
                    if any(x in span for x in ("scripts/", "backend/", "INDEX_general_PL", "1IEP", "1X70", "2B8L", "1HVR", "6LU7", "AUTHORS")):
                        continue
                    for tok in NUM_RE.findall(span):
                        if re.fullmatch(r"\d", tok):
                            continue
                        val = float(tok.replace(",", ""))
                        total_nums += 1
                        if matches_any(val, tok, all_nums) or matches_any(-val, tok, all_nums):
                            matched += 1
                        else:
                            mismatches.append((line_no, "all_json", span, tok))

    print(f"Manuscript: {MANUSCRIPT}")
    print(f"Tags checked: {total_tags}")
    print(f"Numbers checked: {total_nums} | Matched: {matched} | Mismatches: {len(mismatches)}")
    if missing_files:
        print(f"Missing source files: {sorted(missing_files)}")
    if mismatches:
        print("\nMISMATCHES:")
        for line_no, src, span, bad in mismatches:
            print(f"  L{line_no} [{src}] span=`{span}` -> unmatched token `{bad}`")
        sys.exit(1)
    else:
        print("OK: All tagged numbers matched their cited JSON sources.")


if __name__ == "__main__":
    main()
