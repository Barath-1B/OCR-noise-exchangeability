"""Direct differences between conditions and engines, with clustered intervals.

Two intervals sitting side by side do not quantify a gap. Overlapping intervals
do not imply no difference, non-overlapping ones overstate the evidence, and
neither reports the effect size a reader wants. This computes the differences
themselves.

Two designs, and the distinction matters more than the arithmetic:

**Paired** -- TrOCR against Tesseract on the same 62 handwritten records, with the
same reference transcripts. Each bootstrap draw resamples contributors *once* and
evaluates both engines on that same draw, so the shared corpus variance cancels
and what remains is the engine difference. Treating this as unpaired would inflate
the interval with variance that affects both arms identically.

**Unpaired** -- handwritten against ClinOCR, which are different corpora with
different references. Each arm is resampled independently. This is a
between-corpus contrast, and it is reported as one: the conditions differ in
modality, engine, and corpus at once, so a difference here is not attributable to
handwriting alone. It is descriptive, not causal.

Usage:
    python scripts/analyze_condition_differences.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import dependency_versions, git_state, sha256_file  # noqa: E402

BOOTSTRAP_SEED = 20260906


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-dir", type=Path, default=ROOT / "results" / "real_ocr_benchmark")
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=ROOT / "results" / "real_ocr_baselines" / "tesseract_handwritten",
    )
    parser.add_argument("--propagation-dir", type=Path, default=ROOT / "results" / "ocr_propagation")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "condition_differences")
    parser.add_argument(
        "--amr-root",
        type=Path,
        default=ROOT / "data" / "ocr_benchmarks" / "african_medical_records",
    )
    parser.add_argument(
        "--clinocr-parquet",
        type=Path,
        default=ROOT / "data" / "ocr_benchmarks" / "clinocr_bench" / "normal" / "test-00000-of-00001.parquet",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(1 << 30)
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def group_map(amr_root: Path, clinocr_parquet: Path) -> dict[str, str]:
    groups: dict[str, str] = {}
    metadata = amr_root / "metadata.csv"
    if metadata.is_file():
        for _, row in pd.read_csv(metadata).iterrows():
            groups[str(row["pair_id"])] = f"contributor:{row['contributor']}"
    if clinocr_parquet.is_file():
        frame = pd.read_parquet(clinocr_parquet, columns=["doc_id", "template"])
        for _, row in frame.iterrows():
            groups[str(row["doc_id"])] = f"template:{row['template']}"
    return groups


def cluster(rows: Sequence[dict], groups: dict[str, str]) -> dict[str, list[dict]]:
    """Bucket rows by their cluster key, falling back to the document itself."""
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        key = groups.get(row["document_id"], row["document_id"])
        buckets.setdefault(key, []).append(row)
    return buckets


def ratio(rows: Sequence[dict], numerator: str, denominator: str) -> float | None:
    total = sum(float(r[denominator]) for r in rows)
    if total == 0:
        return None
    return sum(float(r[numerator]) for r in rows) / total


def paired_difference(
    left: Sequence[dict],
    right: Sequence[dict],
    numerator: str,
    denominator: str,
    groups: dict[str, str],
    samples: int,
) -> dict[str, Any] | None:
    """Difference (left - right) over a shared document set, resampled together.

    Both arms are indexed by document id and every draw applies the *same* cluster
    selection to both, which is what makes the comparison paired.
    """
    left_by_id = {r["document_id"]: r for r in left}
    right_by_id = {r["document_id"]: r for r in right}
    shared = sorted(set(left_by_id) & set(right_by_id))
    if not shared:
        return None

    left_point = ratio([left_by_id[d] for d in shared], numerator, denominator)
    right_point = ratio([right_by_id[d] for d in shared], numerator, denominator)
    if left_point is None or right_point is None:
        return None

    buckets: dict[str, list[str]] = {}
    for document_id in shared:
        buckets.setdefault(groups.get(document_id, document_id), []).append(document_id)
    cluster_keys = list(buckets)

    generator = np.random.default_rng(BOOTSTRAP_SEED)
    differences: list[float] = []
    for _ in range(samples):
        picks = generator.integers(0, len(cluster_keys), size=len(cluster_keys))
        drawn = [d for index in picks for d in buckets[cluster_keys[index]]]
        left_value = ratio([left_by_id[d] for d in drawn], numerator, denominator)
        right_value = ratio([right_by_id[d] for d in drawn], numerator, denominator)
        if left_value is None or right_value is None:
            continue
        differences.append(left_value - right_value)

    if not differences:
        return None
    low, high = np.quantile(np.asarray(differences), [0.025, 0.975])
    return {
        "design": "paired (same documents, shared cluster resample)",
        "documents": len(shared),
        "clusters": len(cluster_keys),
        "left": left_point,
        "right": right_point,
        "difference": left_point - right_point,
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
    }


def unpaired_difference(
    left: Sequence[dict],
    right: Sequence[dict],
    numerator: str,
    denominator: str,
    groups: dict[str, str],
    samples: int,
) -> dict[str, Any] | None:
    """Difference between two independent corpora, each resampled on its own clusters."""
    left_point = ratio(left, numerator, denominator)
    right_point = ratio(right, numerator, denominator)
    if left_point is None or right_point is None:
        return None

    left_clusters = list(cluster(left, groups).values())
    right_clusters = list(cluster(right, groups).values())
    generator = np.random.default_rng(BOOTSTRAP_SEED)

    differences: list[float] = []
    for _ in range(samples):
        left_pick = generator.integers(0, len(left_clusters), size=len(left_clusters))
        right_pick = generator.integers(0, len(right_clusters), size=len(right_clusters))
        left_rows = [r for i in left_pick for r in left_clusters[i]]
        right_rows = [r for i in right_pick for r in right_clusters[i]]
        left_value = ratio(left_rows, numerator, denominator)
        right_value = ratio(right_rows, numerator, denominator)
        if left_value is None or right_value is None:
            continue
        differences.append(left_value - right_value)

    if not differences:
        return None
    low, high = np.quantile(np.asarray(differences), [0.025, 0.975])
    return {
        "design": "unpaired (different corpora, independent resamples) -- descriptive only",
        "left_documents": len(left),
        "right_documents": len(right),
        "left": left_point,
        "right": right_point,
        "difference": left_point - right_point,
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
    }


def main() -> int:
    args = parse_args()
    git_at_start = git_state(ROOT)
    groups = group_map(args.amr_root, args.clinocr_parquet)

    benchmark = read_csv_rows(args.benchmark_dir / "per_document.csv")
    baseline = read_csv_rows(args.baseline_dir / "per_document.csv")
    propagation = read_csv_rows(args.propagation_dir / "per_document.csv")
    baseline_propagation = read_csv_rows(
        args.baseline_dir / "propagation" / "per_document.csv"
    )

    def by_condition(rows, condition):
        return [r for r in rows if r["condition"] == condition]

    def entities(rows, condition):
        return [
            r for r in rows
            if r["condition"] == condition and r["extractor"] == "transformer" and r["scope"] == "all"
        ]

    comparisons: dict[str, Any] = {}

    # --- Paired: engine effect, holding the documents fixed --------------------
    trocr_hw = by_condition(benchmark, "handwritten_clinical")
    tess_hw = by_condition(baseline, "handwritten_clinical")
    comparisons["trocr_minus_tesseract_handwritten"] = {
        "question": "On the same handwritten records, how much does TrOCR improve on the printed-engine floor?",
        "cer": paired_difference(trocr_hw, tess_hw, "character_edits", "reference_characters", groups, args.bootstrap_samples),
        "wer": paired_difference(trocr_hw, tess_hw, "word_edits", "reference_words", groups, args.bootstrap_samples),
        "entity_retention": paired_difference(
            entities(propagation, "handwritten_clinical"),
            entities(baseline_propagation, "handwritten_clinical"),
            "retained", "reference_entities", groups, args.bootstrap_samples,
        ),
    }

    # --- Unpaired: corpus contrasts -------------------------------------------
    for name, left_condition, right_condition, question in (
        (
            "handwritten_minus_printed_synthetic",
            "handwritten_clinical",
            "printed_clinical_synthetic",
            "How much worse is real handwriting than clean synthetic print?",
        ),
        (
            "printed_real_minus_printed_synthetic",
            "printed_document_real",
            "printed_clinical_synthetic",
            "How much worse are real noisy scans than clean synthetic print, same engine?",
        ),
    ):
        comparisons[name] = {
            "question": question,
            "cer": unpaired_difference(
                by_condition(benchmark, left_condition), by_condition(benchmark, right_condition),
                "character_edits", "reference_characters", groups, args.bootstrap_samples,
            ),
            "wer": unpaired_difference(
                by_condition(benchmark, left_condition), by_condition(benchmark, right_condition),
                "word_edits", "reference_words", groups, args.bootstrap_samples,
            ),
            "entity_retention": unpaired_difference(
                entities(propagation, left_condition), entities(propagation, right_condition),
                "retained", "reference_entities", groups, args.bootstrap_samples,
            ),
        }

    payload = {
        "_read_this_first": (
            "Paired comparisons hold the document set fixed and resample clusters once "
            "for both arms, so they isolate the engine. Unpaired comparisons span "
            "different corpora that differ in modality, engine and content at once; "
            "they are descriptive and no single cause may be read from them."
        ),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": args.bootstrap_samples,
        "comparisons": comparisons,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (args.output_dir / "manifest.json").write_text(
        json.dumps({
            "study": "condition_differences",
            "git": git_at_start,
            "command_line": sys.argv,
            "python_packages": dependency_versions(),
            "seeds": {"bootstrap_seed": BOOTSTRAP_SEED},
            "inputs": {
                "benchmark": sha256_file(args.benchmark_dir / "per_document.csv"),
                "baseline": sha256_file(args.baseline_dir / "per_document.csv"),
                "propagation": sha256_file(args.propagation_dir / "per_document.csv"),
            },
            "outputs": {"summary_sha256": sha256_file(summary_path)},
        }, indent=2),
        encoding="utf-8",
    )

    for name, block in comparisons.items():
        print(f"\n{name}\n  {block['question']}")
        for metric in ("cer", "wer", "entity_retention"):
            result = block[metric]
            if result is None:
                print(f"  {metric:18s} not computable")
                continue
            low, high = result["ci95"]
            flag = "*" if result["excludes_zero"] else " "
            print(
                f"  {metric:18s} {result['left']*100:6.2f}% - {result['right']*100:6.2f}% = "
                f"{result['difference']*100:+7.2f}pp [{low*100:+.2f}, {high*100:+.2f}] {flag}"
            )
    print("\n* interval excludes zero")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
