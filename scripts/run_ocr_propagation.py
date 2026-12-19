"""Measure how real OCR error propagates into clinical entity extraction.

This is the end-to-end half of the real-OCR study. `run_real_ocr_benchmark.py`
established what the OCR layer does to *characters*; this script establishes what
that does to the *clinical entities* a downstream stage recovers.

Method. For every document in `results/real_ocr_benchmark/per_document.csv` we run
the same entity extractor twice -- once over the true transcript, once over the OCR
hypothesis the benchmark actually produced -- and compare the two entity multisets.
No new OCR inference happens here; the hypotheses were saved by the benchmark.

Why the reference side is the target, not a gold annotation. These corpora carry no
expert entity annotation, and the project's silver-standard dictionary tagging is
coupled to the evaluator vocabulary (see `scripts/ingest_mtsamples.py`), which is
precisely the coupling that forced the (N-1)/N artifact the paper withdraws. Scoring
hypothesis-side entities against reference-side entities from the *same* extractor
removes that degree of freedom: the extractor is held constant and the only variable
is input degradation. The quantity measured is therefore entity survival under real
OCR error, not NER accuracy, and it must not be reported as the latter.

Two extractors are run because one invites the obvious objection. The dictionary
extractor is coupled to this project's SNOMED lexicon; the transformer extractor
(`d4data/biomedical-ner-all`) is an independent model that never saw that lexicon.
A collapse visible under both is a property of the OCR error, not of the lexicon.

Outputs, in `results/ocr_propagation/`:
  per_document.csv  one row per (document, extractor, scope)
  summary.json      per-condition aggregates with clustered bootstrap intervals
  manifest.json     input hashes, model revision, git state, device, versions
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from src.pipeline.stage5_ner import MEDICATION_LABELS, NERStage  # noqa: E402
from src.pipeline.stage5_ner_transformer import TransformerNERStage  # noqa: E402
from src.provenance import dependency_versions, git_state, sha256_file  # noqa: E402

# Same seed as the OCR benchmark, so the two studies' intervals are drawn from one
# reproducible stream rather than two arbitrary ones.
BOOTSTRAP_SEED = 20260906

#: Exact snapshot of the transformer extractor. Pinned so the manifest records
#: which weights produced the numbers rather than a name that can move.
NER_REVISION = "015a4050c9ac99722e61c547aa9b4282bcbedc7f"

# Entity scopes reported side by side. "all" is every entity the extractor emits;
# "medication" restricts to MEDICATION_LABELS, the one coarse type shared by the
# dictionary, transformer and ground-truth label schemes (see stage5_ner.py).
SCOPES = ("all", "medication")

CSV_COLUMNS = [
    "condition",
    "document_id",
    "group_type",
    "group",
    "extractor",
    "scope",
    "cer",
    "wer",
    "reference_entities",
    "hypothesis_entities",
    "retained",
    "lost",
    "spurious",
    "partial",
    "unrelated_spurious",
    "retained_partial",
    "retention",
    "retention_partial",
    "precision",
    "spurious_share",
    "unrelated_spurious_share",
    "reference_entity_texts",
    "hypothesis_entity_texts",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-dir", type=Path, default=ROOT / "results" / "real_ocr_benchmark")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ocr_propagation")
    parser.add_argument(
        "--amr-root",
        type=Path,
        default=ROOT / "data" / "ocr_benchmarks" / "african_medical_records",
        help="Supplies the document -> contributor map used for clustered intervals.",
    )
    parser.add_argument(
        "--clinocr-parquet",
        type=Path,
        default=ROOT / "data" / "ocr_benchmarks" / "clinocr_bench" / "normal" / "test-00000-of-00001.parquet",
        help="Supplies the document -> template map used for clustered intervals.",
    )
    parser.add_argument(
        "--clinocr-pair-keys",
        action="store_true",
        help="Also map ClinOCR documents keyed without their subset prefix "
        "(t<template>_s<sample>, as results/image_conditions writes them) to their "
        "template. Off by default, which keeps those documents as singleton clusters.",
    )
    parser.add_argument("--snomed-mapping", type=Path, default=ROOT / "data" / "snomed_mapping.csv")
    parser.add_argument("--ner-model", default="d4data/biomedical-ner-all")
    parser.add_argument(
        "--ner-revision",
        default=NER_REVISION,
        help="Exact model snapshot. Pinned by default: an unpinned model id is a "
        "moving target and the manifest would record nothing about which weights ran.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="Torch device index for the transformer extractor; -1 is CPU.",
    )
    parser.add_argument(
        "--extractors",
        default="dictionary,transformer",
        help="Comma-separated subset of: dictionary, transformer.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute every aggregate from the written per_document.csv and "
        "assert it matches summary.json. Writes nothing.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# The measurement
# ---------------------------------------------------------------------------


def entity_multiset(entities: Sequence[dict], scope: str) -> Counter:
    """Normalized entity surface texts as a multiset.

    A multiset, not a set: a document that mentions a drug three times and loses
    two of them has lost two mentions, and a set would record that as zero loss.
    Surface text is normalized with the project's existing entity normalizer, so
    "Metformin," and "metformin" are one mention rather than two.
    """
    counter: Counter = Counter()
    for entity in entities:
        if scope == "medication" and str(entity.get("label", "")) not in MEDICATION_LABELS:
            continue
        normalized = NERStage._normalize_entity_text(entity["text"])
        if normalized:
            counter[normalized] += 1
    return counter


#: Shortest normalized string allowed to establish a partial match. Below this a
#: containment test is meaningless -- "1" is a substring of half the corpus.
MIN_PARTIAL_LENGTH = 4


def partial_pairs(lost: Counter, spurious: Counter) -> int:
    """Greedy one-to-one count of lost/spurious pairs related by containment.

    Entity normalization strips separators, so an OCR boundary shift turns one
    entity into a miss *and* an invention: reference "104bpm" against hypothesis
    "104bpmregulargood", or reference "400mg1tabletevery12hours373" against
    hypothesis "400mg". Counting those as pure hallucination overstates the
    invention rate and understates survival.

    Containment is deliberately the weakest useful test. It separates "OCR
    mangled the boundary" from "the model produced a concept with no textual
    basis in the page" -- which is what the hallucination claim needs -- without
    a similarity threshold tuned against the very output being measured.
    """
    remaining = list(spurious.elements())
    pairs = 0
    for lost_text in lost.elements():
        if len(lost_text) < MIN_PARTIAL_LENGTH:
            continue
        for index, candidate in enumerate(remaining):
            if len(candidate) < MIN_PARTIAL_LENGTH:
                continue
            if lost_text in candidate or candidate in lost_text:
                remaining.pop(index)
                pairs += 1
                break
    return pairs


def propagation_counts(reference_entities: Sequence[dict], hypothesis_entities: Sequence[dict], scope: str) -> dict[str, Any]:
    """Retained / lost / spurious mention counts for one document.

    retained   mentions present in both the reference and the hypothesis
    lost       mentions the OCR error destroyed
    spurious   mentions found only in the hypothesis

    `retained` is a strict exact-string count and is the conservative primary
    figure. `partial` splits off the subset of the lost/spurious mass that is a
    boundary artifact rather than a true loss or invention, giving an upper bound
    on survival and a cleaner lower bound on hallucination. Reporting only one of
    the two would either overstate the collapse or understate it.
    """
    reference = entity_multiset(reference_entities, scope)
    hypothesis = entity_multiset(hypothesis_entities, scope)

    retained = sum((reference & hypothesis).values())
    lost_counter = reference - hypothesis
    spurious_counter = hypothesis - reference
    lost = sum(lost_counter.values())
    spurious = sum(spurious_counter.values())
    partial = partial_pairs(lost_counter, spurious_counter)
    reference_total = sum(reference.values())
    hypothesis_total = sum(hypothesis.values())

    return {
        "reference_entities": reference_total,
        "hypothesis_entities": hypothesis_total,
        "retained": retained,
        "lost": lost,
        "spurious": spurious,
        "partial": partial,
        # Entities the extractor produced with no textual basis in any reference
        # entity: the hallucination count, once boundary artifacts are removed.
        "unrelated_spurious": spurious - partial,
        # Survival if a boundary-shifted match is credited. Upper bound.
        "retained_partial": retained + partial,
        # Left empty rather than 0.0 when the denominator is absent. A document
        # with no reference entities has no retention rate; recording 0.0 would
        # drag every corpus mean toward zero for documents that never had
        # anything to lose. This is the empty-set condition from
        # tests/test_metric_degeneracy.py, applied to a new metric.
        "retention": retained / reference_total if reference_total else None,
        "retention_partial": (retained + partial) / reference_total if reference_total else None,
        "precision": retained / hypothesis_total if hypothesis_total else None,
        "spurious_share": spurious / hypothesis_total if hypothesis_total else None,
        "unrelated_spurious_share": (
            (spurious - partial) / hypothesis_total if hypothesis_total else None
        ),
        "reference_entity_texts": " | ".join(sorted(reference.elements())),
        "hypothesis_entity_texts": " | ".join(sorted(hypothesis.elements())),
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def clustered_bootstrap(
    rows: Sequence[dict[str, Any]], numerator: str, denominator: str, samples: int
) -> dict[str, Any]:
    """Percentile interval for a ratio of sums, resampling clusters then documents.

    The handwritten corpus is 62 documents from 15 contributors and per-contributor
    WER spans 59.3%-112.0%. Resampling documents alone treats those as 62
    independent draws and understates the interval, because the dominant variance
    is between writers. Resampling contributors with replacement -- and every
    document of each drawn contributor -- propagates writer variance into the
    interval. Where a condition has no grouping (FUNSD), clusters are singleton
    documents and this reduces exactly to the document bootstrap.
    """
    clusters: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        clusters.setdefault(row["group"] or row["document_id"], []).append(row)
    cluster_list = list(clusters.values())

    numerators = np.asarray([sum(r[numerator] for r in c) for c in cluster_list], dtype=np.float64)
    denominators = np.asarray([sum(r[denominator] for r in c) for c in cluster_list], dtype=np.float64)

    if denominators.sum() == 0:
        return {"point": None, "ci95": None, "clusters": len(cluster_list)}

    generator = np.random.default_rng(BOOTSTRAP_SEED)
    values = np.empty(samples, dtype=np.float64)
    drawn = 0
    for index in range(samples):
        selection = generator.integers(0, len(cluster_list), size=len(cluster_list))
        total = denominators[selection].sum()
        if total == 0:
            continue
        values[drawn] = numerators[selection].sum() / total
        drawn += 1
    if drawn == 0:
        return {"point": None, "ci95": None, "clusters": len(cluster_list)}

    lower, upper = np.quantile(values[:drawn], [0.025, 0.975])
    return {
        "point": float(numerators.sum() / denominators.sum()),
        "ci95": [float(lower), float(upper)],
        "clusters": len(cluster_list),
        "bootstrap_draws": drawn,
    }


def summarize(rows: Sequence[dict[str, Any]], samples: int) -> dict[str, Any]:
    """Corpus-level aggregates for one (condition, extractor, scope) cell."""
    reference_entities = sum(r["reference_entities"] for r in rows)
    hypothesis_entities = sum(r["hypothesis_entities"] for r in rows)
    retained = sum(r["retained"] for r in rows)

    scored = [r for r in rows if r["reference_entities"] > 0]
    return {
        "documents": len(rows),
        "documents_with_reference_entities": len(scored),
        "reference_entities": reference_entities,
        "hypothesis_entities": hypothesis_entities,
        "retained": retained,
        "lost": sum(r["lost"] for r in rows),
        "spurious": sum(r["spurious"] for r in rows),
        "partial": sum(r["partial"] for r in rows),
        "unrelated_spurious": sum(r["unrelated_spurious"] for r in rows),
        "retained_partial": sum(r["retained_partial"] for r in rows),
        # Micro-averaged over mentions, matching the corpus CER/WER convention in
        # the OCR benchmark: sum of numerators over sum of denominators.
        "corpus_retention": clustered_bootstrap(rows, "retained", "reference_entities", samples),
        "corpus_retention_partial": clustered_bootstrap(
            rows, "retained_partial", "reference_entities", samples
        ),
        "corpus_precision": clustered_bootstrap(rows, "retained", "hypothesis_entities", samples),
        "corpus_spurious_share": clustered_bootstrap(rows, "spurious", "hypothesis_entities", samples),
        "corpus_unrelated_spurious_share": clustered_bootstrap(
            rows, "unrelated_spurious", "hypothesis_entities", samples
        ),
        "median_document_retention": (
            float(np.median([r["retention"] for r in scored])) if scored else None
        ),
    }


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_group_map(
    amr_root: Path, clinocr_parquet: Path, pair_keys: bool = False
) -> dict[str, tuple[str, str]]:
    """document_id -> (group_type, group).

    Contributors for the handwritten condition, templates for ClinOCR. FUNSD has
    no grouping variable and is deliberately absent, so its documents cluster as
    singletons. `pair_keys` additionally maps the subset-stripped ClinOCR ids the
    image-condition benchmark uses.
    """
    groups: dict[str, tuple[str, str]] = {}

    metadata_path = amr_root / "metadata.csv"
    if metadata_path.is_file():
        metadata = pd.read_csv(metadata_path)
        for _, row in metadata.iterrows():
            groups[str(row["pair_id"])] = ("contributor", str(row["contributor"]))

    if clinocr_parquet.is_file():
        frame = pd.read_parquet(clinocr_parquet, columns=["doc_id", "template"])
        for _, row in frame.iterrows():
            groups[str(row["doc_id"])] = ("template", str(row["template"]))

    if pair_keys and clinocr_parquet.is_file():
        from analyze_error_structure import read_templates

        for document_id, template in read_templates(clinocr_parquet).items():
            groups.setdefault(document_id, ("template", template))

    return groups


def build_extractors(args: argparse.Namespace) -> dict[str, Any]:
    """Instantiate the requested extractors, failing loudly on an unknown name.

    Both are exposed through a uniform `extract(text) -> list[dict]` callable so
    the measurement loop does not branch on extractor type.
    """
    requested = [name.strip() for name in args.extractors.split(",") if name.strip()]
    unknown = set(requested) - {"dictionary", "transformer"}
    if unknown:
        raise ValueError(f"Unknown extractor(s): {sorted(unknown)}")

    extractors: dict[str, Any] = {}
    if "dictionary" in requested:
        snomed = pd.read_csv(args.snomed_mapping)
        extractors["dictionary"] = NERStage(snomed)
    if "transformer" in requested:
        extractors["transformer"] = TransformerNERStage(
            args.ner_model, revision=args.ner_revision, device=args.device
        )
    return extractors


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify(output_dir: Path, samples: int) -> int:
    """Recompute every summary aggregate from per_document.csv and compare.

    This is the check the OCR benchmark report claimed but never shipped: an
    independent recomputation from the saved per-document rows, so a summary that
    drifted from its own artifact is caught mechanically.
    """
    summary_path = output_dir / "summary.json"
    csv_path = output_dir / "per_document.csv"
    if not summary_path.is_file() or not csv_path.is_file():
        print(f"FAIL: nothing to verify in {output_dir}", file=sys.stderr)
        return 1

    published = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = load_rows(csv_path)

    mismatches: list[str] = []
    checked = 0
    for condition, by_extractor in published["conditions"].items():
        for extractor, by_scope in by_extractor.items():
            for scope, expected in by_scope.items():
                subset = [
                    r for r in rows
                    if r["condition"] == condition and r["extractor"] == extractor and r["scope"] == scope
                ]
                actual = summarize(subset, samples)
                for key in (
                    "documents",
                    "reference_entities",
                    "hypothesis_entities",
                    "retained",
                    "lost",
                    "spurious",
                    "partial",
                    "unrelated_spurious",
                    "retained_partial",
                ):
                    checked += 1
                    if actual[key] != expected[key]:
                        mismatches.append(
                            f"{condition}/{extractor}/{scope}.{key}: "
                            f"summary={expected[key]} recomputed={actual[key]}"
                        )
                checked += 1
                recomputed = actual["corpus_retention"]["point"]
                stated = expected["corpus_retention"]["point"]
                if recomputed is None or stated is None:
                    if recomputed is not stated:
                        mismatches.append(f"{condition}/{extractor}/{scope}.corpus_retention: {stated} vs {recomputed}")
                elif abs(recomputed - stated) > 1e-12:
                    mismatches.append(
                        f"{condition}/{extractor}/{scope}.corpus_retention: "
                        f"summary={stated} recomputed={recomputed}"
                    )

    if mismatches:
        print(f"FAIL: {len(mismatches)} mismatch(es) against {csv_path}:", file=sys.stderr)
        for line in mismatches:
            print(f"  {line}", file=sys.stderr)
        return 1

    print(f"OK: {checked} aggregate values recomputed from {csv_path} and matched {summary_path}.")
    return 0


def load_rows(csv_path: Path) -> list[dict[str, Any]]:
    """Read per_document.csv back with numeric columns restored."""
    csv.field_size_limit(1 << 30)
    integer_columns = {
        "reference_entities", "hypothesis_entities", "retained", "lost", "spurious",
        "partial", "unrelated_spurious", "retained_partial",
    }
    float_columns = {
        "cer", "wer", "retention", "retention_partial", "precision",
        "spurious_share", "unrelated_spurious_share",
    }
    rows: list[dict[str, Any]] = []
    with csv_path.open(encoding="utf-8", newline="") as source:
        for raw in csv.DictReader(source):
            row: dict[str, Any] = dict(raw)
            for column in integer_columns:
                row[column] = int(raw[column])
            for column in float_columns:
                row[column] = float(raw[column]) if raw[column] != "" else None
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    if args.verify:
        return verify(args.output_dir, args.bootstrap_samples)

    benchmark_csv = args.benchmark_dir / "per_document.csv"
    if not benchmark_csv.is_file():
        raise FileNotFoundError(
            f"{benchmark_csv} not found. Run scripts/run_real_ocr_benchmark.py first."
        )

    csv.field_size_limit(1 << 30)
    with benchmark_csv.open(encoding="utf-8", newline="") as source:
        benchmark_rows = list(csv.DictReader(source))
    if not benchmark_rows:
        raise ValueError(f"{benchmark_csv} is empty")

    groups = load_group_map(args.amr_root, args.clinocr_parquet, args.clinocr_pair_keys)
    git_at_start = git_state(ROOT)
    extractors = build_extractors(args)
    if not extractors:
        raise ValueError("No extractors selected")

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for position, benchmark_row in enumerate(benchmark_rows, start=1):
        document_id = benchmark_row["document_id"]
        group_type, group = groups.get(document_id, ("none", ""))
        for extractor_name, stage in extractors.items():
            reference_entities = stage._extract_entities(benchmark_row["reference"])
            hypothesis_entities = stage._extract_entities(benchmark_row["hypothesis"])
            for scope in SCOPES:
                rows.append({
                    "condition": benchmark_row["condition"],
                    "document_id": document_id,
                    "group_type": group_type,
                    "group": group,
                    "extractor": extractor_name,
                    "scope": scope,
                    "cer": float(benchmark_row["cer"]),
                    "wer": float(benchmark_row["wer"]),
                    **propagation_counts(reference_entities, hypothesis_entities, scope),
                })
        if position % 20 == 0 or position == len(benchmark_rows):
            print(f"  {position}/{len(benchmark_rows)} documents", flush=True)

    elapsed = time.perf_counter() - started
    transformer_stage = extractors.get("transformer")
    windowing_counts = {
        "documents_windowed": getattr(transformer_stage, "documents_windowed", 0),
        "windows_run": getattr(transformer_stage, "windows_run", 0),
    }

    conditions: dict[str, dict[str, dict[str, Any]]] = {}
    for condition in dict.fromkeys(r["condition"] for r in rows):
        conditions[condition] = {}
        for extractor_name in extractors:
            conditions[condition][extractor_name] = {}
            for scope in SCOPES:
                subset = [
                    r for r in rows
                    if r["condition"] == condition and r["extractor"] == extractor_name and r["scope"] == scope
                ]
                conditions[condition][extractor_name][scope] = summarize(subset, args.bootstrap_samples)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_document_path = args.output_dir / "per_document.csv"
    with per_document_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "_read_this_first": (
            "These are entity-survival measurements, not NER accuracy. The target is "
            "the entity set the SAME extractor recovers from the true transcript, so "
            "the only variable is OCR input degradation. Nothing here is evidence "
            "about NER quality, clinical correctness, or patient safety. "
            "corpus_retention is strict exact-string survival and is the conservative "
            "figure; corpus_retention_partial credits boundary-shifted matches and is "
            "an upper bound. Report the pair, never one alone. The hallucination "
            "quantity is unrelated_spurious -- hypothesis entities sharing no substring "
            "with any reference entity -- NOT the raw spurious count, which includes "
            "boundary artifacts of entity normalization."
        ),
        "study": "real OCR to clinical entity propagation",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_unit": "cluster (contributor / template) with document fallback",
        "extractors": {
            "dictionary": "SNOMED dictionary lookup, coupled to this project's lexicon",
            "transformer": args.ner_model,
        },
        "scopes": {
            "all": "every entity the extractor emits",
            "medication": "entities whose label is in MEDICATION_LABELS",
        },
        "elapsed_seconds": elapsed,
        "conditions": conditions,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "study": "ocr_propagation",
        # Captured before this run wrote anything, so it answers "was the code
        # clean when the run started" rather than "did the run create files".
        "git": git_at_start,
        "command_line": sys.argv,
        "arguments": {key: str(value) for key, value in sorted(vars(args).items())},
        "python_packages": dependency_versions(),
        "device": "cpu" if args.device < 0 else f"cuda:{args.device}",
        "torch": _torch_description(),
        "ner_model": args.ner_model,
        "ner_revision": args.ner_revision,
        "seeds": {"bootstrap_seed": BOOTSTRAP_SEED},
        "method": {
            "windowing": {
                "max_window_tokens": TransformerNERStage._MAX_WINDOW_TOKENS,
                "overlap_tokens": TransformerNERStage._WINDOW_OVERLAP_TOKENS,
                "documents_windowed": windowing_counts["documents_windowed"],
                "windows_run": windowing_counts["windows_run"],
                "note": (
                    "The encoder accepts 512 positions and the HF pipeline truncates "
                    "silently past that. Overlapping token windows are mapped back to "
                    "document offsets and deduplicated by span."
                ),
            },
            "entity_normalization": (
                "NERStage._normalize_entity_text: lowercase, then strip all "
                "non-alphanumeric characters. Mentions are compared as multisets."
            ),
            "partial_match_rule": (
                f"Containment in either direction, both strings at least "
                f"{MIN_PARTIAL_LENGTH} characters, matched greedily one-to-one."
            ),
            "bootstrap": (
                f"{args.bootstrap_samples} resamples of clusters "
                "(contributor for handwritten, template for ClinOCR, singleton "
                "documents otherwise); 2.5/97.5 percentile interval of a ratio of sums."
            ),
            "aggregation": "micro-average: sum of numerators over sum of denominators",
        },
        "inputs": {
            "benchmark_per_document_sha256": sha256_file(benchmark_csv),
            "benchmark_summary_sha256": (
                sha256_file(args.benchmark_dir / "summary.json")
                if (args.benchmark_dir / "summary.json").is_file() else None
            ),
            "snomed_mapping_sha256": sha256_file(args.snomed_mapping),
        },
        "code_sha256": {
            path.relative_to(ROOT).as_posix(): sha256_file(path)
            for path in (
                Path(__file__).resolve(),
                ROOT / "src" / "pipeline" / "stage5_ner.py",
                ROOT / "src" / "pipeline" / "stage5_ner_transformer.py",
            )
        },
        "outputs": {
            "per_document_sha256": sha256_file(per_document_path),
            "summary_sha256": sha256_file(summary_path),
        },
        "counts": {"documents": len(benchmark_rows), "rows": len(rows)},
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nWrote {len(rows)} rows to {args.output_dir} in {elapsed:.1f}s")
    for condition, by_extractor in conditions.items():
        print(f"\n{condition}")
        for extractor_name, by_scope in by_extractor.items():
            for scope in SCOPES:
                cell = by_scope[scope]
                retention = cell["corpus_retention"]
                if retention["point"] is None:
                    print(f"  {extractor_name:12s} {scope:10s} no reference entities")
                    continue
                low, high = retention["ci95"]
                partial = cell["corpus_retention_partial"]["point"]
                print(
                    f"  {extractor_name:12s} {scope:10s} "
                    f"retention {retention['point']:.3f} [{low:.3f}, {high:.3f}]  "
                    f"partial {partial:.3f}  "
                    f"ref={cell['reference_entities']:4d} lost={cell['lost']:4d} "
                    f"spurious={cell['spurious']:4d} (unrelated {cell['unrelated_spurious']:4d})"
                )
    return 0


def _torch_description() -> str:
    """Record the torch build, because a CPU wheel and a CUDA wheel are not
    interchangeable evidence for a timed inference run."""
    try:
        import torch

        return f"{torch.__version__} cuda_available={torch.cuda.is_available()}"
    except Exception:  # pragma: no cover - torch is a hard dependency in practice
        return "not installed"


if __name__ == "__main__":
    raise SystemExit(main())
