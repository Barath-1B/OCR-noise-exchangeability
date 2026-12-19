"""Independently recompute the propagation aggregates from per_document.csv.

`run_ocr_propagation.py --verify` re-runs that script's own `summarize()` over its
own CSV. That detects artifact drift -- a summary.json edited or left stale -- but
it cannot detect a mistake *inside* `summarize()`, because the check and the thing
checked are the same function. A bug there would be confirmed, not caught.

This verifier imports nothing from `run_ocr_propagation.py`. It re-derives every
published aggregate from the per-document rows using plain arithmetic written
against the definitions in the report, including an independently implemented
cluster bootstrap. Two implementations agreeing is evidence; one implementation
agreeing with itself is not.

Deliberately duplicated logic. This file is the one place in the repository where
copy-and-paste is the point: sharing a helper with the code under test would
reintroduce exactly the coupling it exists to break.

Exit code 0 if every aggregate matches, 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Ratios of summed integers: the counts must match exactly, and the rates are
# compared with a tolerance that absorbs summation order only.
RATE_TOLERANCE = 1e-9
BOOTSTRAP_SEED = 20260906


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "ocr_propagation")
    parser.add_argument(
        "--check-intervals",
        action="store_true",
        help="Also re-derive the bootstrap intervals. Off by default because it "
        "re-runs 10,000 resamples per cell; the point estimates and counts are "
        "the values a reader acts on.",
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, Any]]:
    csv.field_size_limit(1 << 30)
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def independent_bootstrap(
    cluster_numerators: list[int], cluster_denominators: list[int], samples: int
) -> tuple[float, float] | None:
    """Percentile interval over clusters, written from the method description.

    Mirrors the documented procedure -- resample clusters with replacement, take
    the ratio of summed numerators to summed denominators, report the 2.5th and
    97.5th percentiles -- without importing the original implementation.
    """
    if sum(cluster_denominators) == 0:
        return None
    numerators = np.asarray(cluster_numerators, dtype=np.float64)
    denominators = np.asarray(cluster_denominators, dtype=np.float64)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    count = len(numerators)
    values: list[float] = []
    for _ in range(samples):
        picks = generator.integers(0, count, size=count)
        total = denominators[picks].sum()
        if total == 0:
            continue
        values.append(numerators[picks].sum() / total)
    if not values:
        return None
    low, high = np.quantile(np.asarray(values), [0.025, 0.975])
    return float(low), float(high)


def main() -> int:
    args = parse_args()
    csv_path = args.results_dir / "per_document.csv"
    summary_path = args.results_dir / "summary.json"
    for path in (csv_path, summary_path):
        if not path.is_file():
            print(f"FAIL: {path} not found", file=sys.stderr)
            return 1

    rows = read_rows(csv_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    published = summary["conditions"]
    samples = int(summary.get("bootstrap_samples", 10000))

    # Independent aggregation: plain sums per (condition, extractor, scope).
    totals: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    clusters: dict[tuple[str, str, str], dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    documents: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    for row in rows:
        key = (row["condition"], row["extractor"], row["scope"])
        reference = int(row["reference_entities"])
        hypothesis = int(row["hypothesis_entities"])
        retained = int(row["retained"])
        lost = int(row["lost"])
        spurious = int(row["spurious"])
        partial = int(row["partial"])

        bucket = totals[key]
        bucket["reference_entities"] += reference
        bucket["hypothesis_entities"] += hypothesis
        bucket["retained"] += retained
        bucket["lost"] += lost
        bucket["spurious"] += spurious
        bucket["partial"] += partial
        bucket["unrelated_spurious"] += spurious - partial
        bucket["retained_partial"] += retained + partial
        documents[key].add(row["document_id"])

        # Row-level internal consistency: the parts must add up before any
        # aggregate built from them can be trusted.
        if retained + lost != reference:
            print(
                f"FAIL: {row['document_id']}/{row['extractor']}/{row['scope']}: "
                f"retained({retained}) + lost({lost}) != reference({reference})",
                file=sys.stderr,
            )
            return 1
        if retained + spurious != hypothesis:
            print(
                f"FAIL: {row['document_id']}/{row['extractor']}/{row['scope']}: "
                f"retained({retained}) + spurious({spurious}) != hypothesis({hypothesis})",
                file=sys.stderr,
            )
            return 1

        cluster_key = row["group"] or row["document_id"]
        cluster = clusters[key][cluster_key]
        cluster["retained"] += retained
        cluster["reference_entities"] += reference
        cluster["retained_partial"] += retained + partial
        cluster["hypothesis_entities"] += hypothesis

    mismatches: list[str] = []
    checked = 0

    for condition, by_extractor in published.items():
        for extractor, by_scope in by_extractor.items():
            for scope, expected in by_scope.items():
                key = (condition, extractor, scope)
                actual = totals.get(key)
                if actual is None:
                    mismatches.append(f"{condition}/{extractor}/{scope}: no rows in {csv_path.name}")
                    continue

                for field in (
                    "reference_entities", "hypothesis_entities", "retained", "lost",
                    "spurious", "partial", "unrelated_spurious", "retained_partial",
                ):
                    checked += 1
                    if actual[field] != expected[field]:
                        mismatches.append(
                            f"{condition}/{extractor}/{scope}.{field}: "
                            f"summary={expected[field]} independent={actual[field]}"
                        )

                checked += 1
                if len(documents[key]) != expected["documents"]:
                    mismatches.append(
                        f"{condition}/{extractor}/{scope}.documents: "
                        f"summary={expected['documents']} independent={len(documents[key])}"
                    )

                # Rates, re-derived rather than read.
                for name, numerator, denominator in (
                    ("corpus_retention", "retained", "reference_entities"),
                    ("corpus_retention_partial", "retained_partial", "reference_entities"),
                    ("corpus_precision", "retained", "hypothesis_entities"),
                    ("corpus_spurious_share", "spurious", "hypothesis_entities"),
                    ("corpus_unrelated_spurious_share", "unrelated_spurious", "hypothesis_entities"),
                ):
                    checked += 1
                    stated = expected[name]["point"]
                    total = actual[denominator]
                    recomputed = actual[numerator] / total if total else None
                    if recomputed is None or stated is None:
                        if (recomputed is None) != (stated is None):
                            mismatches.append(
                                f"{condition}/{extractor}/{scope}.{name}: "
                                f"summary={stated} independent={recomputed}"
                            )
                    elif abs(recomputed - stated) > RATE_TOLERANCE:
                        mismatches.append(
                            f"{condition}/{extractor}/{scope}.{name}: "
                            f"summary={stated!r} independent={recomputed!r}"
                        )

                checked += 1
                if expected["corpus_retention"]["clusters"] != len(clusters[key]):
                    mismatches.append(
                        f"{condition}/{extractor}/{scope}.clusters: "
                        f"summary={expected['corpus_retention']['clusters']} "
                        f"independent={len(clusters[key])}"
                    )

                if args.check_intervals:
                    grouped = list(clusters[key].values())
                    interval = independent_bootstrap(
                        [c["retained"] for c in grouped],
                        [c["reference_entities"] for c in grouped],
                        samples,
                    )
                    stated_interval = expected["corpus_retention"]["ci95"]
                    checked += 1
                    if interval is None or stated_interval is None:
                        if (interval is None) != (stated_interval is None):
                            mismatches.append(
                                f"{condition}/{extractor}/{scope}.ci95: "
                                f"summary={stated_interval} independent={interval}"
                            )
                    elif any(
                        abs(a - b) > RATE_TOLERANCE for a, b in zip(interval, stated_interval)
                    ):
                        mismatches.append(
                            f"{condition}/{extractor}/{scope}.ci95: "
                            f"summary={stated_interval} independent={list(interval)}"
                        )

    for (condition, extractor, scope), bucket in sorted(totals.items()):
        if scope != "all":
            continue
        reference = bucket["reference_entities"]
        rate = bucket["retained"] / reference if reference else float("nan")
        print(
            f"{condition:30s} {extractor:12s} ref={reference:5d} "
            f"retained={bucket['retained']:5d} retention={rate:.6f}"
        )

    if mismatches:
        print(f"\nFAIL: {len(mismatches)} disagreement(s) with {summary_path}:", file=sys.stderr)
        for line in mismatches:
            print(f"  {line}", file=sys.stderr)
        return 1

    print(f"\nOK: {checked} values independently recomputed from {csv_path.name} and matched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
