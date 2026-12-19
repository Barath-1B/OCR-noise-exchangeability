"""Run OCR on paired handwritten and printed clinical document benchmarks."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pipeline.real_ocr import (  # noqa: E402
    TesseractEngine,
    TrOCREngine,
    error_counts,
    normalize_text,
    sha256_file,
)

AMR_REPOSITORY = "Nigeria-Health-data-OCR-pipeline/African-Medical-Records"
AMR_REVISION = "fa27d29dae4128ac45f035fd580928c84bec4e98"
CLINOCR_REPOSITORY = "ClinOCR-Bench/ClinOCR-Bench"
CLINOCR_REVISION = "cb7c0c48a4f3d1c9054fb6548ccef84768983472"
BOOTSTRAP_SEED = 20260906


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--amr-root",
        type=Path,
        default=ROOT / "data" / "ocr_benchmarks" / "african_medical_records",
    )
    parser.add_argument(
        "--clinocr-parquet",
        type=Path,
        default=ROOT
        / "data"
        / "ocr_benchmarks"
        / "clinocr_bench"
        / "normal"
        / "test-00000-of-00001.parquet",
    )
    parser.add_argument(
        "--funsd-root",
        type=Path,
        default=ROOT / "data" / "ocr_benchmarks" / "funsd" / "testing_data",
    )
    parser.add_argument(
        "--trocr-model",
        help="Required unless --handwritten-engine is tesseract.",
    )
    parser.add_argument("--tesseract-exe", type=Path, required=True)
    parser.add_argument(
        "--handwritten-engine",
        choices=("trocr", "tesseract"),
        default="trocr",
        help="Engine for the handwritten condition. 'tesseract' runs whole pages "
        "through the printed engine with no line segmentation, as a baseline "
        "floor: it anchors the claim that handwriting recognition is inadequate "
        "to a comparison rather than leaving it asserted against one model. "
        "Baseline runs must use a separate --output-dir.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "real_ocr_benchmark"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Override TrOCR's per-line generation budget. Omitted, the checkpoint "
        "default of 20 tokens applies. Raising it is not free -- TrOCR's failure "
        "mode is repetition, so a longer budget can turn a short wrong line into a "
        "long wrong one -- so both settings are measured rather than assumed. "
        "Sensitivity runs must use a separate --output-dir.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--limit", type=int, help="Development-only limit per condition")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def load_checkpoint(path: Path, overwrite: bool) -> dict[str, dict[str, Any]]:
    if overwrite or not path.exists():
        return {}
    values = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["document_id"]): row for row in values}


def scored_row(
    *,
    condition: str,
    document_id: str,
    reference: str,
    hypothesis: str,
    page_count: int,
    line_count: int | None,
    elapsed_seconds: float,
) -> dict[str, Any]:
    counts = error_counts(reference, hypothesis)
    return {
        "condition": condition,
        "document_id": document_id,
        "page_count": page_count,
        "line_count": line_count,
        "reference_characters": counts.reference_characters,
        "hypothesis_characters": len(normalize_text(hypothesis)),
        "character_edits": counts.character_edits,
        "cer": counts.cer,
        "reference_words": counts.reference_words,
        "hypothesis_words": len(normalize_text(hypothesis).split()),
        "word_edits": counts.word_edits,
        "wer": counts.wer,
        "exact_match": normalize_text(reference) == normalize_text(hypothesis),
        "elapsed_seconds": elapsed_seconds,
        "reference": reference,
        "hypothesis": hypothesis,
    }


def bootstrap_corpus_interval(
    rows: list[dict[str, Any]], numerator: str, denominator: str, samples: int
) -> list[float]:
    random_generator = np.random.default_rng(BOOTSTRAP_SEED)
    numerators = np.asarray([row[numerator] for row in rows], dtype=np.float64)
    denominators = np.asarray([row[denominator] for row in rows], dtype=np.float64)
    values = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        selection = random_generator.integers(0, len(rows), size=len(rows))
        total_denominator = denominators[selection].sum()
        values[index] = numerators[selection].sum() / total_denominator
    lower, upper = np.quantile(values, [0.025, 0.975])
    return [float(lower), float(upper)]


def clustered_bootstrap_interval(
    rows: list[dict[str, Any]],
    numerator: str,
    denominator: str,
    samples: int,
    groups: dict[str, str] | None,
) -> list[float]:
    """Percentile interval resampling CLUSTERS, then taking every row in each.

    Per-contributor WER on the handwritten corpus spans 59.3%-112.0% across 15
    writers, so the dominant variance is between writers, not between documents.
    A document bootstrap treats 62 correlated records as 62 independent draws and
    reports an interval that is too narrow. Where no grouping exists (FUNSD) each
    document is its own cluster and this reduces exactly to the document
    bootstrap, which is why one code path serves all three conditions.
    """
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = (groups or {}).get(row["document_id"], row["document_id"])
        buckets.setdefault(key, []).append(row)
    clusters = list(buckets.values())

    numerators = np.asarray(
        [sum(r[numerator] for r in c) for c in clusters], dtype=np.float64
    )
    denominators = np.asarray(
        [sum(r[denominator] for r in c) for c in clusters], dtype=np.float64
    )

    generator = np.random.default_rng(BOOTSTRAP_SEED)
    values = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        selection = generator.integers(0, len(clusters), size=len(clusters))
        values[index] = numerators[selection].sum() / denominators[selection].sum()
    lower, upper = np.quantile(values, [0.025, 0.975])
    return [float(lower), float(upper)]


def leave_one_cluster_out(
    rows: list[dict[str, Any]],
    numerator: str,
    denominator: str,
    groups: dict[str, str] | None,
) -> list[dict[str, Any]]:
    """Corpus rate recomputed with each cluster removed in turn.

    A bootstrap interval says how much the estimate moves under resampling; this
    says whether one writer or template is carrying the headline. They answer
    different questions and the second is the one a reader doubts first.
    """
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = (groups or {}).get(row["document_id"], row["document_id"])
        buckets.setdefault(key, []).append(row)
    if len(buckets) < 2:
        return []

    baseline = sum(r[numerator] for r in rows) / sum(r[denominator] for r in rows)
    results = []
    for held_out in sorted(buckets):
        kept = [r for key, group in buckets.items() if key != held_out for r in group]
        rate = sum(r[numerator] for r in kept) / sum(r[denominator] for r in kept)
        results.append({
            "excluded": held_out,
            "documents_excluded": len(buckets[held_out]),
            "rate_without": rate,
            "delta_from_baseline": rate - baseline,
        })
    return sorted(results, key=lambda entry: abs(entry["delta_from_baseline"]), reverse=True)


def summarize_condition(
    rows: list[dict[str, Any]],
    samples: int,
    groups: dict[str, str] | None = None,
    cluster_unit: str = "document",
) -> dict[str, Any]:
    character_edits = sum(row["character_edits"] for row in rows)
    reference_characters = sum(row["reference_characters"] for row in rows)
    word_edits = sum(row["word_edits"] for row in rows)
    reference_words = sum(row["reference_words"] for row in rows)
    summary = {
        "documents": len(rows),
        "pages": sum(row["page_count"] for row in rows),
        "reference_characters": reference_characters,
        "reference_words": reference_words,
        "corpus_cer": character_edits / reference_characters,
        "corpus_cer_document_bootstrap_95ci": bootstrap_corpus_interval(
            rows, "character_edits", "reference_characters", samples
        ),
        "corpus_wer": word_edits / reference_words,
        "corpus_wer_document_bootstrap_95ci": bootstrap_corpus_interval(
            rows, "word_edits", "reference_words", samples
        ),
        "median_document_cer": float(np.median([row["cer"] for row in rows])),
        "median_document_wer": float(np.median([row["wer"] for row in rows])),
        "exact_match_documents": sum(bool(row["exact_match"]) for row in rows),
        "total_elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
    }

    # Clustered intervals are the ones to quote where a grouping exists; the
    # document intervals above are retained so the difference between the two is
    # visible rather than silently swapped.
    summary["cluster_unit"] = cluster_unit
    summary["clusters"] = len(
        {(groups or {}).get(row["document_id"], row["document_id"]) for row in rows}
    )
    summary["corpus_cer_clustered_bootstrap_95ci"] = clustered_bootstrap_interval(
        rows, "character_edits", "reference_characters", samples, groups
    )
    summary["corpus_wer_clustered_bootstrap_95ci"] = clustered_bootstrap_interval(
        rows, "word_edits", "reference_words", samples, groups
    )
    summary["leave_one_cluster_out_wer"] = leave_one_cluster_out(
        rows, "word_edits", "reference_words", groups
    )
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "condition",
        "document_id",
        "page_count",
        "line_count",
        "reference_characters",
        "hypothesis_characters",
        "character_edits",
        "cer",
        "reference_words",
        "hypothesis_words",
        "word_edits",
        "wer",
        "exact_match",
        "elapsed_seconds",
        "reference",
        "hypothesis",
    ]
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def group_summary_row(
    condition: str, group_type: str, group: str, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    character_edits = sum(row["character_edits"] for row in rows)
    reference_characters = sum(row["reference_characters"] for row in rows)
    word_edits = sum(row["word_edits"] for row in rows)
    reference_words = sum(row["reference_words"] for row in rows)
    return {
        "condition": condition,
        "group_type": group_type,
        "group": group,
        "documents": len(rows),
        "pages": sum(row["page_count"] for row in rows),
        "corpus_cer": character_edits / reference_characters,
        "corpus_wer": word_edits / reference_words,
    }


def write_group_csv(
    path: Path,
    handwritten_rows: list[dict[str, Any]],
    amr_metadata: pd.DataFrame,
    printed_rows: list[dict[str, Any]],
    printed_frame: pd.DataFrame,
) -> None:
    rows: list[dict[str, Any]] = []
    handwritten_by_id = {row["document_id"]: row for row in handwritten_rows}
    for contributor, frame in amr_metadata.groupby("contributor", sort=True):
        group_rows = [handwritten_by_id[str(pair_id)] for pair_id in frame["pair_id"]]
        rows.append(
            group_summary_row(
                "handwritten_clinical", "contributor", str(contributor), group_rows
            )
        )
    printed_by_id = {row["document_id"]: row for row in printed_rows}
    for template, frame in printed_frame.groupby("template", sort=True):
        group_rows = [printed_by_id[str(doc_id)] for doc_id in frame["doc_id"]]
        rows.append(
            group_summary_row(
                "printed_clinical_synthetic", "template", str(template), group_rows
            )
        )
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def funsd_reference(annotation_path: Path) -> str:
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    fields = sorted(
        annotation.get("form", []),
        key=lambda field: (field["box"][1], field["box"][0]),
    )
    return " ".join(
        str(field.get("text", "")).strip()
        for field in fields
        if str(field.get("text", "")).strip()
    )


def directory_fingerprint(paths: list[Path], root: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.bootstrap_samples < 100:
        raise ValueError("batch-size must be positive and bootstrap-samples must be at least 100")
    if args.handwritten_engine == "trocr" and not args.trocr_model:
        raise ValueError("--trocr-model is required unless --handwritten-engine is tesseract")
    if args.handwritten_engine != "trocr" and args.output_dir.name == "real_ocr_benchmark":
        raise ValueError(
            "A baseline run must not write into the primary result directory. "
            "Pass --output-dir results/real_ocr_baselines/<name>."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    handwritten_checkpoint = args.output_dir / "handwritten_checkpoint.json"
    printed_checkpoint = args.output_dir / "printed_checkpoint.json"

    metadata_path = args.amr_root / "metadata.csv"
    if (
        not metadata_path.is_file()
        or not args.clinocr_parquet.is_file()
        or not args.funsd_root.is_dir()
    ):
        raise FileNotFoundError("Pinned benchmark data are missing; see the benchmark report setup")

    handwritten_rows_by_id = load_checkpoint(handwritten_checkpoint, args.overwrite)
    amr_metadata = pd.read_csv(metadata_path)
    if args.limit is not None:
        amr_metadata = amr_metadata.iloc[: args.limit]
    pending_handwritten = [
        row for _, row in amr_metadata.iterrows() if row["pair_id"] not in handwritten_rows_by_id
    ]
    if pending_handwritten:
        if args.handwritten_engine == "trocr":
            handwritten_engine = TrOCREngine(
                args.trocr_model,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            handwritten_engine = TesseractEngine(args.tesseract_exe)
        for position, row in enumerate(pending_handwritten, start=1):
            image_paths = [args.amr_root / value for value in str(row["htr_file"]).split(";")]
            truth_path = args.amr_root / str(row["truth_file"])
            if any(not path.is_file() for path in image_paths) or not truth_path.is_file():
                raise FileNotFoundError(f"Incomplete AMR pair: {row['pair_id']}")
            started = time.perf_counter()
            if args.handwritten_engine == "trocr":
                hypothesis, line_count = handwritten_engine.transcribe_pages(image_paths)
            else:
                # Whole pages, no line segmentation: the point of the floor is what
                # a printed-text engine recovers unaided, not a tuned variant of it.
                hypothesis = "\n\n".join(
                    handwritten_engine.transcribe_path(path) for path in image_paths
                )
                line_count = None
            result = scored_row(
                condition="handwritten_clinical",
                document_id=str(row["pair_id"]),
                reference=truth_path.read_text(encoding="utf-8"),
                hypothesis=hypothesis,
                page_count=len(image_paths),
                line_count=line_count,
                elapsed_seconds=time.perf_counter() - started,
            )
            handwritten_rows_by_id[result["document_id"]] = result
            atomic_json(handwritten_checkpoint, list(handwritten_rows_by_id.values()))
            print(
                f"handwritten {position}/{len(pending_handwritten)} {result['document_id']} "
                f"lines={line_count} CER={result['cer']:.3f} WER={result['wer']:.3f}",
                flush=True,
            )

    tesseract = TesseractEngine(args.tesseract_exe)
    printed_rows_by_id = load_checkpoint(printed_checkpoint, args.overwrite)
    printed_frame = pd.read_parquet(args.clinocr_parquet)
    if set(printed_frame["subset"]) != {"normal"}:
        raise ValueError("Expected only the ClinOCR normal-quality condition")
    if args.limit is not None:
        printed_frame = printed_frame.iloc[: args.limit]
    pending_printed = [
        row for _, row in printed_frame.iterrows() if row["doc_id"] not in printed_rows_by_id
    ]
    for position, row in enumerate(pending_printed, start=1):
        image_value = row["image"]
        if not isinstance(image_value, dict) or not image_value.get("bytes"):
            raise ValueError(f"Missing embedded image bytes: {row['doc_id']}")
        started = time.perf_counter()
        hypothesis = tesseract.transcribe_bytes(image_value["bytes"])
        result = scored_row(
            condition="printed_clinical_synthetic",
            document_id=str(row["doc_id"]),
            reference=str(row["ground_truth"]),
            hypothesis=hypothesis,
            page_count=1,
            line_count=None,
            elapsed_seconds=time.perf_counter() - started,
        )
        printed_rows_by_id[result["document_id"]] = result
        atomic_json(printed_checkpoint, list(printed_rows_by_id.values()))
        print(
            f"printed {position}/{len(pending_printed)} {result['document_id']} "
            f"CER={result['cer']:.3f} WER={result['wer']:.3f}",
            flush=True,
        )

    funsd_checkpoint = args.output_dir / "printed_real_checkpoint.json"
    funsd_rows_by_id = load_checkpoint(funsd_checkpoint, args.overwrite)
    funsd_annotations = sorted((args.funsd_root / "annotations").glob("*.json"))
    if args.limit is not None:
        funsd_annotations = funsd_annotations[: args.limit]
    pending_funsd = [
        path for path in funsd_annotations if path.stem not in funsd_rows_by_id
    ]
    for position, annotation_path in enumerate(pending_funsd, start=1):
        candidates = sorted((args.funsd_root / "images").glob(f"{annotation_path.stem}.*"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected one FUNSD image for {annotation_path.stem}; found {len(candidates)}"
            )
        started = time.perf_counter()
        hypothesis = tesseract.transcribe_path(candidates[0])
        result = scored_row(
            condition="printed_document_real",
            document_id=annotation_path.stem,
            reference=funsd_reference(annotation_path),
            hypothesis=hypothesis,
            page_count=1,
            line_count=None,
            elapsed_seconds=time.perf_counter() - started,
        )
        funsd_rows_by_id[result["document_id"]] = result
        atomic_json(funsd_checkpoint, list(funsd_rows_by_id.values()))
        print(
            f"printed-real {position}/{len(pending_funsd)} {result['document_id']} "
            f"CER={result['cer']:.3f} WER={result['wer']:.3f}",
            flush=True,
        )

    handwritten_rows = [handwritten_rows_by_id[str(value)] for value in amr_metadata["pair_id"]]
    printed_rows = [printed_rows_by_id[str(value)] for value in printed_frame["doc_id"]]
    funsd_rows = [funsd_rows_by_id[path.stem] for path in funsd_annotations]
    all_rows = handwritten_rows + printed_rows + funsd_rows
    write_csv(args.output_dir / "per_document.csv", all_rows)
    write_group_csv(
        args.output_dir / "by_group.csv",
        handwritten_rows,
        amr_metadata,
        printed_rows,
        printed_frame,
    )

    complete_run = args.limit is None
    summary = {
        "run_status": "complete" if complete_run else "development_subset",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "normalization": "Unicode NFKC, casefold, non-word characters to spaces, whitespace collapse",
        "metrics": {
            "cer": "total character Levenshtein edits / total normalized reference characters",
            "wer": "total word-token Levenshtein edits / total normalized reference words",
            "confidence_interval": (
                f"95% percentile interval from {args.bootstrap_samples} document-level bootstrap "
                f"resamples; seed {BOOTSTRAP_SEED}"
            ),
        },
        "conditions_are_not_a_controlled_engine_comparison": True,
        "conditions": {
            "handwritten_clinical": {
                "dataset": "African Medical Records",
                "dataset_repository": AMR_REPOSITORY,
                "dataset_revision": AMR_REVISION,
                "license": "CC-BY-4.0",
                "provenance": "volunteer-produced/synthesized clinical content, handwritten by contributors",
                "contributors": int(amr_metadata["contributor"].nunique()),
                "engine": (
                    "microsoft/trocr-large-handwritten with deterministic projection line segmentation"
                    if args.handwritten_engine == "trocr"
                    else f"{tesseract.version()} whole-page baseline floor, no line segmentation"
                ),
                "handwritten_engine": args.handwritten_engine,
                "max_new_tokens": args.max_new_tokens,
                "decode_truncation": (
                    {
                        "lines_decoded": handwritten_engine.lines_decoded,
                        "lines_truncated": handwritten_engine.lines_truncated,
                        "truncation_rate": handwritten_engine.truncation_rate,
                        "definition": "a line decode that terminated without an EOS token",
                    }
                    if args.handwritten_engine == "trocr" and pending_handwritten
                    else None
                ),
                "model_source": str(args.trocr_model) if args.handwritten_engine == "trocr" else None,
                "generation": (
                    "checkpoint defaults; no runtime token-length override"
                    if args.handwritten_engine == "trocr"
                    else None
                ),
                **summarize_condition(
                    handwritten_rows,
                    args.bootstrap_samples,
                    groups={
                        str(row["pair_id"]): str(row["contributor"])
                        for _, row in amr_metadata.iterrows()
                    },
                    cluster_unit="contributor",
                ),
            },
            "printed_clinical_synthetic": {
                "dataset": "ClinOCR-Bench normal-quality test split",
                "dataset_repository": CLINOCR_REPOSITORY,
                "dataset_revision": CLINOCR_REVISION,
                "license": "MIT",
                "provenance": "synthetic clinical content rendered as document images",
                "templates": int(printed_frame["template"].nunique()),
                "engine": tesseract.version(),
                "psm": tesseract.psm,
                **summarize_condition(
                    printed_rows,
                    args.bootstrap_samples,
                    groups={
                        str(row["doc_id"]): str(row["template"])
                        for _, row in printed_frame.iterrows()
                    },
                    cluster_unit="template",
                ),
            },
            "printed_document_real": {
                "dataset": "FUNSD official test split",
                "dataset_source": "https://guillaumejaume.github.io/FUNSD/",
                "license": "research, education, and non-commercial use",
                "provenance": "real noisy scanned forms; content is not clinical",
                "engine": tesseract.version(),
                "psm": tesseract.psm,
                "ground_truth_order": "annotation fields sorted by top then left bounding-box coordinate",
                **summarize_condition(funsd_rows, args.bootstrap_samples),
            },
        },
    }
    atomic_json(args.output_dir / "summary.json", summary)
    manifest = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "code_sha256": {
            "runner": sha256_file(Path(__file__)),
            "real_ocr_module": sha256_file(ROOT / "src" / "pipeline" / "real_ocr.py"),
            "stage1_module": sha256_file(ROOT / "src" / "pipeline" / "stage1_ocr.py"),
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            package: importlib.metadata.version(package)
            for package in [
                "torch",
                "transformers",
                "Pillow",
                "numpy",
                "pandas",
                "pyarrow",
                "Levenshtein",
                "scipy",
            ]
        },
        "arguments": {key: str(value) for key, value in vars(args).items()},
        "inputs": {
            "amr_metadata_sha256": sha256_file(metadata_path),
            "clinocr_normal_test_parquet_sha256": sha256_file(args.clinocr_parquet),
            "funsd_test_files_sha256": directory_fingerprint(
                list((args.funsd_root / "images").glob("*"))
                + list((args.funsd_root / "annotations").glob("*.json")),
                args.funsd_root,
            ),
        },
        "dataset_revisions": {
            AMR_REPOSITORY: AMR_REVISION,
            CLINOCR_REPOSITORY: CLINOCR_REVISION,
        },
        "bootstrap_seed": BOOTSTRAP_SEED,
        "checkpoint_rows": {
            "handwritten_clinical": len(handwritten_rows),
            "printed_clinical_synthetic": len(printed_rows),
            "printed_document_real": len(funsd_rows),
        },
    }
    atomic_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
