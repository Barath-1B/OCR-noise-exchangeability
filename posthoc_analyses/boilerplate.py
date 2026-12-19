"""Off-page ("boilerplate") lines in the saved TrOCR transcripts.

This is a line-for-line copy of the D2 rule that produced the paper's
"off-page text is 35.5% of insertions" figure (
scripts/diagnose_w14.py::d2, rules in results/diagnostics/DIAGNOSTIC_RULES.md):

  A line of a raw TrOCR transcript (split on newline) is boilerplate if its
  normalize_text form either
    (a) contains one of the markers 1961 / navigation menu / download as pdf /
        printable version, or
    (b) is at least 4 characters long, occurs in the TrOCR output of at least 3
        distinct documents, and is not a substring of any of the 62 normalised
        reference transcripts.

Nothing here changes a saved file; it only reads them.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from Levenshtein import distance as levenshtein_distance
from Levenshtein import editops

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.real_ocr import normalize_text  # noqa: E402

csv.field_size_limit(2**31 - 1)
CONDITION = "handwritten_clinical"
MARKERS = ("1961", "navigation menu", "download as pdf", "printable version")


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_benchmark(benchmark_csv: Path) -> dict[str, dict[str, str]]:
    return {r["document_id"]: r for r in read_csv(benchmark_csv) if r["condition"] == CONDITION}


def detect(bench: dict[str, dict[str, str]]) -> dict:
    """Return the boilerplate rule fitted on these transcripts, plus per-document lines."""
    refs = {d: normalize_text(r["reference"]) for d, r in bench.items()}
    raw_lines = {d: r["hypothesis"].split("\n") for d, r in bench.items()}
    norm_lines = {d: [normalize_text(x) for x in ls] for d, ls in raw_lines.items()}
    lines = {d: [x for x in ls if x] for d, ls in norm_lines.items()}
    for d, ls in lines.items():
        assert " ".join(ls) == normalize_text(bench[d]["hypothesis"]), d
    docs_with = Counter()
    for ls in lines.values():
        docs_with.update(set(ls))
    discovered = sorted(x for x, n in docs_with.items()
                        if n >= 3 and len(x) >= 4 and not any(x in ref for ref in refs.values()))
    disc = set(discovered)

    def is_bp(x: str) -> bool:
        return any(m in x for m in MARKERS) or x in disc

    return {"refs": refs, "raw_lines": raw_lines, "norm_lines": norm_lines, "lines": lines,
            "discovered": discovered, "is_bp": is_bp}


def per_document(bench: dict[str, dict[str, str]], rule: dict) -> list[dict]:
    """One row per document: boilerplate counts, original and adjusted CER."""
    is_bp, refs, lines = rule["is_bp"], rule["refs"], rule["lines"]
    rows = []
    for d in sorted(bench):
        ref, ls = refs[d], lines[d]
        hyp = " ".join(ls)
        spans, pos = [], 0
        for x in ls:
            if is_bp(x):
                spans.append((pos, pos + len(x)))
            pos += len(x) + 1
        inbp = np.zeros(len(hyp) + 1, bool)
        for a, b in spans:
            inbp[a:b] = True
        ins = [dp for op, _, dp in editops(ref, hyp) if op == "insert"]
        kept = [x for x in ls if not is_bp(x)]
        hyp_adj = " ".join(kept)
        n = len(ref)
        rows.append({
            "document_id": d,
            "reference_characters": n,
            "hypothesis_chars": len(hyp),
            "boilerplate_lines": len(spans),
            "boilerplate_chars": sum(b - a for a, b in spans),
            "insertions": len(ins),
            "insertions_in_boilerplate": int(sum(inbp[dp] for dp in ins)),
            "cer_original": levenshtein_distance(ref, hyp) / n if n else 0.0,
            "cer_adjusted": levenshtein_distance(ref, hyp_adj) / n if n else 0.0,
        })
    return rows


def adjusted_raw_hypothesis(document_id: str, rule: dict) -> str:
    """Raw TrOCR text with boilerplate lines dropped (other lines untouched)."""
    raw, norm, is_bp = rule["raw_lines"][document_id], rule["norm_lines"][document_id], rule["is_bp"]
    kept = [r for r, n in zip(raw, norm) if not (n and is_bp(n))]
    return "\n".join(kept)
