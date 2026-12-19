"""Characterize the structure of real OCR error on handwritten clinical records.

Stage 1 of the matched-error simulator study (`final/03_METHODOLOGY.md`). It answers
a question that aggregate CER cannot: *what shape* does real OCR error take? A
simulator can match a corpus on error rate and still distribute that error
completely differently, and whether that difference reaches the downstream endpoint
is the question the paper exists to test.

No new OCR inference happens here. The hypotheses were produced and saved by
`run_real_ocr_benchmark.py`; this script only aligns them against their references.

What is measured, per `final/05_BUILD_PLAN.md` step 1:

  operation mix        proportions of replace / delete / insert
  run lengths          maximal runs of consecutive damaged reference positions,
                       reported as a full distribution rather than a mean
  token selectivity    damage rate by token frequency AND by token length, each
                       against the uniform baseline (see below)
  alignment ambiguity  how much of the recovered structure is an artifact of
                       tie-breaking (see below)

Why insertions do not open a run. `Levenshtein.editops` reports, for each edit, the
position in the *source* it applies at. A replace or a delete consumes a reference
character, so that position is damaged. An insertion consumes none -- its `spos` is
the gap the inserted character falls into -- so counting it as a damaged position
would merge two genuinely separate runs across an undamaged character. Runs are
therefore taken over replace and delete positions only.

Why the length baseline is mandatory, not decorative. Longer tokens present more
corruption opportunities, so "long words are hit harder" is true under *uniform*
noise too and is not on its own evidence of selectivity. The baseline here is
closed-form rather than simulated: under i.i.d. per-character damage at rate p, a
token of length L survives with probability (1-p)^L, so

    P(damaged) = 1 - (1 - p) ** L

which needs no RNG, no generator (that is step 2), and is monotone in L by
construction. A selectivity claim is the *excess* of the observed rate over this
curve, never the observed rate alone.

p is the document's damaged-position rate, not its CER. CER counts insertions in
the numerator and can exceed 1.0 on this corpus (AMR_001 is 1.08), which would make
(1-p)^L meaningless. The damaged-position rate is in [0, 1] by construction and is
the quantity the baseline actually concerns.

The alignment-ambiguity diagnostic. At 55% CER a reference/hypothesis pair has many
distinct alignments of equal, optimal cost, and `editops` returns one of them by a
fixed tie-breaking rule. If the recovered operation mix is an artifact of that rule
rather than a property of the error, the structural layer of this paper is not
sound -- risk 2 in `final/06_OPEN_ITEMS.md`. Re-aligning the reversed strings costs
one call, is guaranteed to yield the same optimal distance (asserted), and forces a
different traceback through the ties. The reported shift is total-variation distance
between the two operation mixes. Small shift: the structure survives its own
tie-breaking. Large shift: it does not, and the paper leans on the retention gap.

The contributor split. Step 4 fits generator properties on training contributors and
evaluates on held-out ones; fitting and evaluating on the same documents produces an
optimistic result. The split is assigned here, once, so every later stage inherits
one definition. It uses no RNG: contributors are ordered by descending document
count then name, and every third is held out. At N=15 a seeded shuffle can place
every prolific writer on one side; round-robin over the sorted order cannot.

Outputs, in `results/error_structure/`:
  per_document.csv  one row per document, with its split
  summary.json      corpus and per-split aggregates, distributions, diagnostics
  manifest.json     input hashes, git state, code hashes, versions
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from Levenshtein import distance as levenshtein_distance
from Levenshtein import editops

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.real_ocr import normalize_text  # noqa: E402
from src.provenance import dependency_versions, git_state, sha256_file  # noqa: E402

#: The study's condition. The printed corpora are scored by the same benchmark but
#: are not the subject of the simulator study.
CONDITION = "handwritten_clinical"

#: Every third contributor, over the (-documents, name) ordering, is held out.
HELD_OUT_EVERY = 3

#: Reported bucket edges. Open-ended on the right; a token of length 40 is not a
#: different phenomenon from one of length 12 at this corpus size.
LENGTH_BUCKETS = ((1, 3), (4, 6), (7, 10), (11, None))
FREQUENCY_BUCKETS = ((1, 1), (2, 5), (6, 20), (21, None))

# Reference and hypothesis transcripts live in the CSV, and a page of handwriting
# exceeds the default 128 KB field limit.
csv.field_size_limit(1 << 24)


# --------------------------------------------------------------------------- #
# alignment primitives
# --------------------------------------------------------------------------- #
def operation_counts(reference: str, hypothesis: str) -> Counter:
    """Counts of replace / delete / insert in one optimal alignment.

    The counts sum to the Levenshtein distance by definition; callers assert it
    rather than trusting it, because a silent disagreement here would corrupt every
    downstream proportion.
    """
    counts = Counter({"replace": 0, "delete": 0, "insert": 0})
    for op, _spos, _dpos in editops(reference, hypothesis):
        counts[op] += 1
    return counts


def damaged_positions(reference: str, hypothesis: str) -> list[int]:
    """Sorted reference indices consumed by a replace or a delete.

    Insertions are excluded deliberately -- see the module docstring.
    """
    return sorted(
        spos for op, spos, _dpos in editops(reference, hypothesis)
        if op in ("replace", "delete")
    )


def runs_of(positions: Sequence[int]) -> list[int]:
    """Lengths of maximal runs of consecutive integers."""
    runs: list[int] = []
    previous: int | None = None
    for position in positions:
        if previous is not None and position == previous + 1:
            runs[-1] += 1
        else:
            runs.append(1)
        previous = position
    return runs


def token_spans(text: str) -> list[tuple[str, int, int]]:
    """(token, start, end) over whitespace-separated tokens of normalized text.

    `normalize_text` has already collapsed every non-word character to a single
    space, so splitting on whitespace is exact rather than a heuristic.
    """
    spans: list[tuple[str, int, int]] = []
    start: int | None = None
    for index, char in enumerate(text):
        if char == " ":
            if start is not None:
                spans.append((text[start:index], start, index))
                start = None
        elif start is None:
            start = index
    if start is not None:
        spans.append((text[start:], start, len(text)))
    return spans


def uniform_damage_probability(length: int, rate: float) -> float:
    """P(a token of `length` characters is damaged) under i.i.d. damage at `rate`.

    The baseline any selectivity claim is measured against. Monotone in `length`
    for any rate in (0, 1), which is the property the test pins.
    """
    return 1.0 - (1.0 - rate) ** length


def mix_proportions(counts: Counter) -> dict[str, float]:
    total = sum(counts[op] for op in ("replace", "delete", "insert"))
    if total == 0:
        return {op: 0.0 for op in ("replace", "delete", "insert")}
    return {op: counts[op] / total for op in ("replace", "delete", "insert")}


def total_variation(left: dict[str, float], right: dict[str, float]) -> float:
    """Total-variation distance between two operation mixes, in [0, 1]."""
    return 0.5 * sum(abs(left[op] - right[op]) for op in ("replace", "delete", "insert"))


def alignment_ambiguity(reference: str, hypothesis: str) -> dict[str, float]:
    """How far the recovered structure moves under a different optimal alignment.

    Reversing both strings preserves the edit distance exactly but forces `editops`
    to break ties in the opposite direction. Any movement is ambiguity, not signal.
    """
    forward = operation_counts(reference, hypothesis)
    reversed_ = operation_counts(reference[::-1], hypothesis[::-1])
    if sum(forward.values()) != sum(reversed_.values()):  # pragma: no cover
        raise AssertionError(
            "reversed alignment changed the edit distance; the alignment is not optimal"
        )
    forward_runs = runs_of(damaged_positions(reference, hypothesis))
    reversed_runs = runs_of(damaged_positions(reference[::-1], hypothesis[::-1]))
    return {
        "mix_total_variation": total_variation(
            mix_proportions(forward), mix_proportions(reversed_)
        ),
        "mean_run_forward": statistics.fmean(forward_runs) if forward_runs else 0.0,
        "mean_run_reversed": statistics.fmean(reversed_runs) if reversed_runs else 0.0,
    }


# --------------------------------------------------------------------------- #
# corpus assembly
# --------------------------------------------------------------------------- #
def assign_splits(doc_counts: Counter) -> dict[str, str]:
    """Deterministic contributor split. No RNG; see the module docstring."""
    ordered = sorted(doc_counts, key=lambda name: (-doc_counts[name], name))
    return {
        name: ("held_out" if index % HELD_OUT_EVERY == HELD_OUT_EVERY - 1 else "train")
        for index, name in enumerate(ordered)
    }


def bucket_label(value: int, buckets: Sequence[tuple[int, int | None]]) -> str:
    for low, high in buckets:
        if high is None:
            if value >= low:
                return f"{low}+"
        elif low <= value <= high:
            return f"{low}-{high}"
    return "unbucketed"


def read_benchmark(path: Path, condition: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["condition"] == condition]


def read_contributors(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["pair_id"]: row["contributor"] for row in csv.DictReader(handle)}


#: Default ClinOCR-Bench parquet. Every subset carries the same doc -> template map.
CLINOCR_PARQUET = (
    ROOT / "data" / "ocr_benchmarks" / "clinocr_bench" / "normal" / "test-00000-of-00001.parquet"
)


def read_templates(path: Path) -> dict[str, str]:
    """document id -> ClinOCR template, under both id forms in use.

    The parquet keys a page as `<subset>_t<template>_s<sample>`; the image-condition
    benchmark strips the subset prefix (`run_image_condition_experiment.py`), so its
    documents are `t<template>_s<sample>`. Both forms map to the same template.
    """
    import pandas as pd

    frame = pd.read_parquet(path, columns=["doc_id", "subset", "template"])
    templates: dict[str, str] = {}
    for doc_id, subset, template in zip(frame["doc_id"], frame["subset"], frame["template"]):
        templates[str(doc_id)] = str(template)
        templates[str(doc_id).removeprefix(f"{subset}_")] = str(template)
    return templates


def read_groups(group_by: str, metadata: Path, clinocr_parquet: Path) -> dict[str, str]:
    """document id -> cluster: AMR contributors by default, ClinOCR templates on request."""
    if group_by == "template":
        return read_templates(clinocr_parquet)
    return read_contributors(metadata)


def read_split_file(path: Path, groups: Iterable[str]) -> dict[str, str]:
    """A fixed train / held-out group split from JSON, covering every group present.

    A group the file does not name is an error, not a silent "train": an unassigned
    cluster would quietly leak into the profile the held-out split is scored against.
    """
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    assignment = {str(name): side for side in ("train", "held_out") for name in split[side]}
    unknown = sorted(set(groups) - set(assignment))
    if unknown:
        raise ValueError(f"groups absent from split file {path}: {unknown}")
    return {name: assignment[name] for name in groups}


def analyze_document(reference_raw: str, hypothesis_raw: str) -> dict[str, Any]:
    """Every structural measurement for one document."""
    reference = normalize_text(reference_raw)
    hypothesis = normalize_text(hypothesis_raw)

    counts = operation_counts(reference, hypothesis)
    edits = sum(counts[op] for op in ("replace", "delete", "insert"))
    distance = levenshtein_distance(reference, hypothesis)
    if edits != distance:  # pragma: no cover - guards a silent corruption
        raise AssertionError(
            f"operation counts sum to {edits} but the edit distance is {distance}"
        )

    damaged = damaged_positions(reference, hypothesis)
    runs = runs_of(damaged)
    damage_rate = len(damaged) / len(reference) if reference else 0.0
    damaged_set = set(damaged)

    tokens = []
    for token, start, end in token_spans(reference):
        tokens.append({
            "token": token,
            "length": end - start,
            "damaged": any(index in damaged_set for index in range(start, end)),
            "baseline": uniform_damage_probability(end - start, damage_rate),
        })

    return {
        "reference_characters": len(reference),
        "hypothesis_characters": len(hypothesis),
        "edits": edits,
        "cer": distance / len(reference) if reference else 0.0,
        "damaged_positions": len(damaged),
        "damage_rate": damage_rate,
        "counts": counts,
        "mix": mix_proportions(counts),
        "runs": runs,
        "tokens": tokens,
        "ambiguity": alignment_ambiguity(reference, hypothesis),
    }


def selectivity_table(
    tokens: Iterable[dict[str, Any]],
    buckets: Sequence[tuple[int, int | None]],
    key: str,
) -> dict[str, dict[str, float]]:
    """Observed damage rate against the uniform baseline, per bucket.

    `excess_over_baseline` is the only column that supports a selectivity claim.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for token in tokens:
        grouped.setdefault(bucket_label(token[key], buckets), []).append(token)

    table = {}
    for label, group in sorted(grouped.items()):
        observed = sum(1 for t in group if t["damaged"]) / len(group)
        baseline = statistics.fmean(t["baseline"] for t in group)
        table[label] = {
            "tokens": len(group),
            "observed_damage_rate": observed,
            "uniform_baseline": baseline,
            "excess_over_baseline": observed - baseline,
        }
    return table


def aggregate(documents: Sequence[dict[str, Any]], frequency: Counter) -> dict[str, Any]:
    """Corpus-level aggregates over a set of per-document analyses."""
    if not documents:
        return {"documents": 0}

    counts: Counter = Counter()
    for document in documents:
        counts.update(document["counts"])
    runs = [length for document in documents for length in document["runs"]]
    tokens = [token for document in documents for token in document["tokens"]]
    for token in tokens:
        token["frequency"] = frequency.get(token["token"], 0)

    reference_characters = sum(d["reference_characters"] for d in documents)
    edits = sum(d["edits"] for d in documents)
    histogram = Counter(runs)

    unseen = [t for t in tokens if t["frequency"] == 0]
    seen = [t for t in tokens if t["frequency"] > 0]

    return {
        "documents": len(documents),
        "reference_characters": reference_characters,
        "edits": edits,
        "corpus_cer": edits / reference_characters if reference_characters else 0.0,
        "damaged_positions": sum(d["damaged_positions"] for d in documents),
        "operation_counts": dict(counts),
        "operation_mix": mix_proportions(counts),
        "runs": {
            "count": len(runs),
            "mean": statistics.fmean(runs) if runs else 0.0,
            "median": statistics.median(runs) if runs else 0.0,
            "max": max(runs) if runs else 0,
            "fraction_at_least_3": (
                sum(1 for length in runs if length >= 3) / len(runs) if runs else 0.0
            ),
            # The full distribution, per the build plan. Reported as a histogram so a
            # simulator can be checked against its shape, not only its mean.
            "histogram": {str(length): histogram[length] for length in sorted(histogram)},
        },
        "selectivity_by_length": selectivity_table(tokens, LENGTH_BUCKETS, "length"),
        "selectivity_by_frequency": selectivity_table(seen, FREQUENCY_BUCKETS, "frequency"),
        "unseen_tokens": {
            "tokens": len(unseen),
            "observed_damage_rate": (
                sum(1 for t in unseen if t["damaged"]) / len(unseen) if unseen else 0.0
            ),
            "uniform_baseline": (
                statistics.fmean(t["baseline"] for t in unseen) if unseen else 0.0
            ),
            "note": "reference tokens absent from the training-contributor vocabulary",
        },
        "alignment_ambiguity": {
            "mean_mix_total_variation": statistics.fmean(
                d["ambiguity"]["mix_total_variation"] for d in documents
            ),
            "max_mix_total_variation": max(
                d["ambiguity"]["mix_total_variation"] for d in documents
            ),
            "mean_run_forward": statistics.fmean(
                d["ambiguity"]["mean_run_forward"] for d in documents
            ),
            "mean_run_reversed": statistics.fmean(
                d["ambiguity"]["mean_run_reversed"] for d in documents
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--benchmark-dir", type=Path, default=ROOT / "results" / "real_ocr_benchmark"
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "data" / "ocr_benchmarks" / "african_medical_records" / "metadata.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "error_structure")
    parser.add_argument("--condition", default=CONDITION)
    parser.add_argument(
        "--group-by",
        choices=("contributor", "template"),
        default="contributor",
        help="Cluster variable. 'template' is for ClinOCR and needs --split-file.",
    )
    parser.add_argument("--clinocr-parquet", type=Path, default=CLINOCR_PARQUET)
    parser.add_argument(
        "--split-file",
        type=Path,
        help="JSON {train: [...], held_out: [...]} fixing the group split. Required with "
        "--group-by template; the contributor split stays the deterministic rule.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    git_at_start = git_state(ROOT)

    benchmark_csv = args.benchmark_dir / "per_document.csv"
    rows = read_benchmark(benchmark_csv, args.condition)
    if not rows:
        print(f"no rows for condition {args.condition!r} in {benchmark_csv}", file=sys.stderr)
        return 1
    contributors = read_groups(args.group_by, args.metadata, args.clinocr_parquet)

    missing = [row["document_id"] for row in rows if row["document_id"] not in contributors]
    if missing:
        print(f"documents absent from the {args.group_by} map: {missing}", file=sys.stderr)
        return 1

    present = Counter(contributors[row["document_id"]] for row in rows)
    if args.group_by == "template":
        if args.split_file is None:
            print("--group-by template requires --split-file", file=sys.stderr)
            return 1
        splits = read_split_file(args.split_file, present)
    else:
        splits = assign_splits(present)

    analyses = []
    for row in rows:
        analysis = analyze_document(row["reference"], row["hypothesis"])
        analysis["document_id"] = row["document_id"]
        analysis["contributor"] = contributors[row["document_id"]]
        analysis["contributor_split"] = splits[analysis["contributor"]]
        analyses.append(analysis)

    # Token frequency is fitted on training contributors only. Using corpus-wide
    # frequency would leak held-out documents into a profile that step 4 evaluates
    # on those same held-out documents.
    train = [a for a in analyses if a["contributor_split"] == "train"]
    held_out = [a for a in analyses if a["contributor_split"] == "held_out"]
    frequency = Counter(
        token["token"] for analysis in train for token in analysis["tokens"]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_document_path = args.output_dir / "per_document.csv"
    fields = [
        "document_id", "contributor", "contributor_split",
        "reference_characters", "hypothesis_characters", "edits", "cer",
        "damaged_positions", "damage_rate",
        "n_replace", "n_delete", "n_insert",
        "p_replace", "p_delete", "p_insert",
        "n_runs", "mean_run", "median_run", "max_run", "fraction_runs_at_least_3",
        "n_tokens", "n_tokens_damaged", "token_damage_rate",
        "mix_total_variation_reversed", "mean_run_reversed",
    ]
    with open(per_document_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for a in analyses:
            runs, tokens = a["runs"], a["tokens"]
            damaged_tokens = sum(1 for t in tokens if t["damaged"])
            writer.writerow({
                "document_id": a["document_id"],
                "contributor": a["contributor"],
                "contributor_split": a["contributor_split"],
                "reference_characters": a["reference_characters"],
                "hypothesis_characters": a["hypothesis_characters"],
                "edits": a["edits"],
                "cer": a["cer"],
                "damaged_positions": a["damaged_positions"],
                "damage_rate": a["damage_rate"],
                "n_replace": a["counts"]["replace"],
                "n_delete": a["counts"]["delete"],
                "n_insert": a["counts"]["insert"],
                "p_replace": a["mix"]["replace"],
                "p_delete": a["mix"]["delete"],
                "p_insert": a["mix"]["insert"],
                "n_runs": len(runs),
                "mean_run": statistics.fmean(runs) if runs else 0.0,
                "median_run": statistics.median(runs) if runs else 0.0,
                "max_run": max(runs) if runs else 0,
                "fraction_runs_at_least_3": (
                    sum(1 for r in runs if r >= 3) / len(runs) if runs else 0.0
                ),
                "n_tokens": len(tokens),
                "n_tokens_damaged": damaged_tokens,
                "token_damage_rate": damaged_tokens / len(tokens) if tokens else 0.0,
                "mix_total_variation_reversed": a["ambiguity"]["mix_total_variation"],
                "mean_run_reversed": a["ambiguity"]["mean_run_reversed"],
            })

    summary = {
        "study": "error_structure",
        "condition": args.condition,
        "split_rule": (
            "contributors ordered by (-documents, name); every "
            f"{HELD_OUT_EVERY}rd held out. Deterministic, no RNG."
        ),
        "contributor_split": {
            "train": sorted(n for n, s in splits.items() if s == "train"),
            "held_out": sorted(n for n, s in splits.items() if s == "held_out"),
            "documents_train": len(train),
            "documents_held_out": len(held_out),
        },
        "token_frequency_fitted_on": "train",
        "baseline": (
            "P(damaged) = 1 - (1 - p)**L at p = the document's damaged-position "
            "rate. Closed form; no RNG. Excess over this curve, not the observed "
            "rate, is what supports a selectivity claim."
        ),
        "alignment_ambiguity_probe": (
            "Both strings reversed and re-aligned. Identical optimal distance "
            "(asserted), opposite tie-breaking. The reported total variation is "
            "how much of the operation mix is an artifact of tie-breaking."
        ),
        "corpus": aggregate(analyses, frequency),
        "train": aggregate(train, frequency),
        "held_out": aggregate(held_out, frequency),
    }
    if args.group_by != "contributor":
        # Downstream readers key on "contributor_split", so the group split keeps that
        # name; these two fields say what the groups actually are. Absent in the
        # default mode, which keeps its output byte-identical.
        summary["split_rule"] = f"{args.group_by}s assigned by {args.split_file.as_posix()}"
        summary["group_by"] = args.group_by
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "study": "error_structure",
        # Captured before this run wrote anything, so it answers "was the code clean
        # when the run started" rather than "did the run create files".
        "git": git_at_start,
        "command_line": sys.argv,
        "arguments": {key: str(value) for key, value in sorted(vars(args).items())},
        "python_packages": dependency_versions(),
        "seeds": {"note": "no RNG is used; the split and the baseline are deterministic"},
        "method": {
            "normalization": "src.pipeline.real_ocr.normalize_text, as used by the benchmark",
            "alignment": "Levenshtein.editops on normalized reference vs hypothesis",
            "runs": "maximal consecutive replace/delete reference positions; inserts excluded",
            "length_baseline": summary["baseline"],
            "ambiguity": summary["alignment_ambiguity_probe"],
            "split": summary["split_rule"],
        },
        "inputs": {
            "benchmark_per_document_sha256": sha256_file(benchmark_csv),
            "metadata_sha256": sha256_file(args.metadata),
        },
        "code_sha256": {
            path.relative_to(ROOT).as_posix(): sha256_file(path)
            for path in (Path(__file__).resolve(), ROOT / "src" / "pipeline" / "real_ocr.py")
        },
        "outputs": {
            "per_document_sha256": sha256_file(per_document_path),
            "summary_sha256": sha256_file(summary_path),
        },
        "counts": {
            "documents": len(analyses),
            "contributors": len(splits),
            "documents_train": len(train),
            "documents_held_out": len(held_out),
        },
    }
    if args.group_by == "template":
        manifest["inputs"]["clinocr_parquet_sha256"] = sha256_file(args.clinocr_parquet)
        manifest["inputs"]["split_file_sha256"] = sha256_file(args.split_file)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    corpus = summary["corpus"]
    mix = corpus["operation_mix"]
    runs = corpus["runs"]
    print(f"\n{len(analyses)} documents, {len(splits)} contributors "
          f"({len(train)} train / {len(held_out)} held-out documents)")
    print(f"corpus CER {corpus['corpus_cer']:.4f} over {corpus['edits']} edits "
          f"and {corpus['reference_characters']} reference characters")
    print(f"operation mix  replace {mix['replace']:.1%} / delete {mix['delete']:.1%} "
          f"/ insert {mix['insert']:.1%}")
    print(f"error runs     {runs['count']} runs, mean {runs['mean']:.2f}, "
          f"median {runs['median']:.0f}, max {runs['max']}, "
          f">=3 {runs['fraction_at_least_3']:.1%}")
    ambiguity = corpus["alignment_ambiguity"]
    print(f"ambiguity      mean mix TV under reversal {ambiguity['mean_mix_total_variation']:.4f}"
          f" (max {ambiguity['max_mix_total_variation']:.4f})")
    print(f"\nWrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
