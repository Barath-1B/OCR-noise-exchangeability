"""Independently recompute the OCR benchmark's CER and WER with JiWER.

`reports/real_ocr_benchmark_2026-09-06.md` claims an independent JiWER
recomputation reproduced every published aggregate. This is that recomputation,
made runnable so the claim is checkable rather than asserted.

Independence is the point, so this shares as little as possible with the code it
checks. `src/pipeline/real_ocr.py` computes edit distance with its own dynamic
programming routine; JiWER computes it with RapidFuzz. Only `normalize_text` is
shared, because the normalization defines what is being measured -- recomputing
under a different normalization would test a different quantity, not verify this
one. A disagreement here means the benchmark's arithmetic is wrong; it cannot
mean its normalization is wrong.

Exit code 0 if every aggregate matches, 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import jiwer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.real_ocr import normalize_text  # noqa: E402

# Corpus rates are ratios of summed integer counts, so exact equality is the
# right test for the counts. The rates themselves are compared with a floating
# point tolerance only to absorb summation order, not real disagreement.
RATE_TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-dir", type=Path, default=ROOT / "results" / "real_ocr_benchmark")
    return parser.parse_args()


def recompute(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Per-condition character and word edit totals, computed by JiWER."""
    conditions: dict[str, dict[str, Any]] = {}
    for row in rows:
        condition = conditions.setdefault(
            row["condition"],
            {"documents": 0, "character_edits": 0, "reference_characters": 0,
             "word_edits": 0, "reference_words": 0},
        )
        reference = normalize_text(row["reference"])
        hypothesis = normalize_text(row["hypothesis"])

        # An empty hypothesis is a legitimate OCR outcome; JiWER rejects an empty
        # reference, which cannot occur here because every document has a
        # transcript. Assert rather than silently skip.
        if not reference:
            raise ValueError(f"Empty reference for {row['document_id']}")

        characters = jiwer.process_characters(reference, hypothesis)
        words = jiwer.process_words(reference, hypothesis or " ")

        condition["documents"] += 1
        condition["character_edits"] += (
            characters.substitutions + characters.deletions + characters.insertions
        )
        condition["reference_characters"] += len(reference)
        condition["word_edits"] += words.substitutions + words.deletions + words.insertions
        condition["reference_words"] += len(reference.split())

    for values in conditions.values():
        values["corpus_cer"] = values["character_edits"] / values["reference_characters"]
        values["corpus_wer"] = values["word_edits"] / values["reference_words"]
    return conditions


def main() -> int:
    args = parse_args()
    csv_path = args.benchmark_dir / "per_document.csv"
    summary_path = args.benchmark_dir / "summary.json"
    for path in (csv_path, summary_path):
        if not path.is_file():
            print(f"FAIL: {path} not found", file=sys.stderr)
            return 1

    csv.field_size_limit(1 << 30)
    with csv_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    recomputed = recompute(rows)
    published = json.loads(summary_path.read_text(encoding="utf-8"))["conditions"]

    mismatches: list[str] = []
    for condition, expected in published.items():
        if condition not in recomputed:
            mismatches.append(f"{condition}: present in summary.json, absent from per_document.csv")
            continue
        actual = recomputed[condition]
        for key in ("documents", "reference_characters", "reference_words"):
            if actual[key] != expected[key]:
                mismatches.append(f"{condition}.{key}: summary={expected[key]} jiwer={actual[key]}")
        for key in ("corpus_cer", "corpus_wer"):
            if abs(actual[key] - expected[key]) > RATE_TOLERANCE:
                mismatches.append(
                    f"{condition}.{key}: summary={expected[key]!r} jiwer={actual[key]!r} "
                    f"(delta {actual[key] - expected[key]:.3e})"
                )

    for condition, values in sorted(recomputed.items()):
        print(
            f"{condition:30s} n={values['documents']:3d} "
            f"CER={values['corpus_cer']:.6f} WER={values['corpus_wer']:.6f}"
        )

    if mismatches:
        print(f"\nFAIL: {len(mismatches)} disagreement(s) with {summary_path}:", file=sys.stderr)
        for line in mismatches:
            print(f"  {line}", file=sys.stderr)
        return 1

    print(f"\nOK: JiWER independently reproduced every aggregate in {summary_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
