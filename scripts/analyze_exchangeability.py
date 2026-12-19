"""Does a simulator matched on CER reproduce real OCR's downstream degradation?

Step 5 of the matched-error simulator study (`final/05_BUILD_PLAN.md`), and the
paper's central table. Every other step exists to make this comparison legitimate:
step 1 characterised the real error, step 2 built generators, step 3 matched them
per document on CER, step 4 pushed both arms through one extractor.

The quantity is the **retention gap**, simulated minus real, at each matched CER
level. A gap of zero is exchangeability -- the simulator predicts what real OCR
does -- and validates the practice of substituting synthetic noise. A gap that is
large, or that changes sign with error rate, means it does not.

**The interval is paired, and that is the point.** The two arms share a corpus, an
extractor and a reference entity set, so most of the variance in either arm's
retention is variance between documents and writers rather than between arms.
Bootstrapping the arms independently and differencing their intervals would carry
that shared variance into the answer twice and give a needlessly wide, and wrongly
centred, interval for the difference. Here one draw of contributors evaluates both
arms, so the shared component cancels inside every resample.

**Clusters are contributors, not documents.** 62 documents come from 15 writers and
per-writer handwriting is far more similar than handwriting in general; a
document-level bootstrap would understate the uncertainty. Resampling contributors
with replacement, and taking every document of each drawn contributor, propagates
writer variance into the interval.

**Realizations are averaged within a document, not treated as independent.** Each
of the K realizations of a document is a redraw of the same generator at the same
calibrated rate, so they are replicates, not extra documents. Pooling them as
independent rows would divide the standard error by a factor the design has not
earned. Per document, the simulated arm's retained count is the mean over its K
realizations; the reference denominator is identical across realizations by
construction and is asserted to be.

**Unmatched cells are excluded by default.** Step 3 recorded 5 cells whose CER
could not be brought within tolerance, all on the corpus's shortest documents where
a single edit exceeds the tolerance. A cell that missed its target is not matched
on CER, so its gap cannot be attributed to error structure. `--include-unmatched`
reports them for inspection; the headline figures exclude them.

**Held-out contributors carry every reported figure.** The generators are
parameterised by a profile fitted on the training contributors, so a gap measured
on those same documents is optimistic. Train, held-out and pooled figures are all
reported, and the held-out column is the one that supports a claim.

A note on what this can and cannot say. Comparing arms that differ in a matched
property and observing the gap change is a **generator ablation**, not causal
mediation. The arms differ by construction in more than the named property, and
nothing here identifies a causal pathway.

Outputs, in `results/exchangeability/`:
  gaps.csv       one row per (generator, level, split, scope, metric)
  summary.json   the central table, the crossover test, and the ablation
  manifest.json  input hashes, git state, code hashes, seeds
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import dependency_versions, git_state, sha256_file  # noqa: E402

#: Same stream as the rest of the study, so intervals are drawn reproducibly.
BOOTSTRAP_SEED = 20260906


def seed_for(*parts: Any) -> int:
    """A stable per-cell bootstrap seed.

    Built with crc32 rather than the builtin `hash`. Python randomizes string
    hashing per process unless PYTHONHASHSEED is fixed, so a seed derived from
    `hash()` silently changes between runs -- which made every interval in this
    analysis non-reproducible and left published intervals disagreeing with a
    re-run of the same code on the same inputs.
    """
    import zlib

    key = "|".join(str(part) for part in parts)
    return BOOTSTRAP_SEED ^ zlib.crc32(key.encode("utf-8"))

REAL_CONDITION = "real_ocr"

#: condition labels written by build_simulated_corpora.py
CONDITION_RE = re.compile(
    r"^(?P<generator>[a-z]+(?:-[a-z]+)?)"
    r"_(?:cer(?P<level>\d+)|(?P<matched>matched))_k(?P<realization>\d+)$"
)

#: The level assigned to the matched arm. Negative so it can never collide with a
#: grid level, and so sorting puts the matched arm first -- it is the primary result.
MATCHED_LEVEL = -1.0

#: (numerator, denominator) for each reported rate. Retention is the endpoint; the
#: others are reported because a simulator can match retention while inventing a
#: completely different number of unsupported mentions.
METRICS = {
    "retention": ("retained", "reference_entities"),
    "retention_partial": ("retained_partial", "reference_entities"),
    "spurious_share": ("spurious", "hypothesis_entities"),
}


def parse_condition(condition: str) -> dict[str, Any] | None:
    match = CONDITION_RE.match(condition)
    if not match:
        return None
    matched = match.group("matched") is not None
    return {
        "generator": match.group("generator"),
        "level": MATCHED_LEVEL if matched else int(match.group("level")) / 100,
        "matched": matched,
        "realization": int(match.group("realization")),
    }


def load_rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def paired_clustered_bootstrap(
    clusters: Sequence[Sequence[str]],
    real: dict[str, tuple[float, float]],
    simulated: dict[str, tuple[float, float]],
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Percentile interval for (simulated - real), resampling contributors.

    `real` and `simulated` map document -> (numerator, denominator). One draw of
    clusters evaluates both arms, so variance shared between them cancels.
    """
    if not clusters:
        return {"point": None, "ci95": None, "clusters": 0}

    real_num = np.array([sum(real[d][0] for d in c) for c in clusters], dtype=np.float64)
    real_den = np.array([sum(real[d][1] for d in c) for c in clusters], dtype=np.float64)
    sim_num = np.array([sum(simulated[d][0] for d in c) for c in clusters], dtype=np.float64)
    sim_den = np.array([sum(simulated[d][1] for d in c) for c in clusters], dtype=np.float64)

    def ratio(num: np.ndarray, den: np.ndarray) -> float | None:
        total = den.sum()
        return float(num.sum() / total) if total > 0 else None

    real_point, sim_point = ratio(real_num, real_den), ratio(sim_num, sim_den)
    if real_point is None or sim_point is None:
        return {"point": None, "ci95": None, "clusters": len(clusters)}

    rng = np.random.default_rng(seed)
    gaps = np.empty(samples, dtype=np.float64)
    valid = 0
    for index in range(samples):
        pick = rng.integers(0, len(clusters), size=len(clusters))
        rd, sd = real_den[pick].sum(), sim_den[pick].sum()
        if rd <= 0 or sd <= 0:
            continue
        gaps[valid] = sim_num[pick].sum() / sd - real_num[pick].sum() / rd
        valid += 1
    if valid == 0:
        return {"point": None, "ci95": None, "clusters": len(clusters)}

    low, high = np.percentile(gaps[:valid], [2.5, 97.5])
    return {
        "point": sim_point - real_point,
        "ci95": [float(low), float(high)],
        "real": real_point,
        "simulated": sim_point,
        "clusters": len(clusters),
        "excludes_zero": bool(low > 0 or high < 0),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--propagation-dir", type=Path, default=ROOT / "results" / "simulator_propagation"
    )
    parser.add_argument(
        "--calibration-dir", type=Path, default=ROOT / "results" / "simulator_calibration"
    )
    parser.add_argument(
        "--error-structure",
        type=Path,
        default=ROOT / "results" / "error_structure" / "summary.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "exchangeability")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument(
        "--per-arm-documents",
        dest="common_documents",
        action="store_false",
        help="Let each generator use its own eligible documents. Off by default: "
        "exclusion is not symmetric across generators, so per-arm sets make the "
        "arm-versus-arm comparison a comparison of document difficulty as much as "
        "of generators.",
    )
    parser.add_argument(
        "--include-unmatched",
        action="store_true",
        help="Keep cells step 3 could not match within tolerance. Off by default: an "
        "unmatched cell is not matched on CER, so its gap is not attributable to "
        "error structure.",
    )
    parser.add_argument(
        "--group-by",
        choices=("contributor", "template"),
        default="contributor",
        help="Cluster variable for the paired bootstrap and the split, read from the "
        "propagation rows' group_type. 'template' is for ClinOCR.",
    )
    parser.add_argument(
        "--restrict-documents",
        type=Path,
        help="File of document ids, one per line. The common document set is "
        "intersected with it, so two analyses can be compared on identical documents.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    git_at_start = git_state(ROOT)

    propagation_csv = args.propagation_dir / "per_document.csv"
    rows = load_rows(propagation_csv)
    if not rows:
        print(f"{propagation_csv} is empty", file=sys.stderr)
        return 1

    structure = json.loads(args.error_structure.read_text(encoding="utf-8"))
    split_of = {
        name: split
        for split, names in (
            ("train", structure["contributor_split"]["train"]),
            ("held_out", structure["contributor_split"]["held_out"]),
        )
        for name in names
    }

    calibration_csv = args.calibration_dir / "per_document.csv"
    # The key must use the same level the condition label parses to. In the matched
    # arm the target is per document, so the label carries MATCHED_LEVEL rather than
    # a number -- keying on the raw target CER here would silently exclude nothing,
    # which is how the most degraded documents slipped into a first run of this.
    unmatched = {
        (
            r["document_id"],
            MATCHED_LEVEL if r.get("target_kind") == "matched"
            else round(float(r["target_cer"]), 2),
            r["generator"],
        )
        for r in load_rows(calibration_csv)
        if r["converged"] != "True"
    }
    if not unmatched:
        print("note: calibration reports no unmatched cells", file=sys.stderr)

    # real[scope][document] -> (numerator, denominator) per metric
    real: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    # simulated[(generator, level)][scope][document] -> list of per-realization values
    simulated: dict[tuple[str, float], dict[str, dict[str, list[dict[str, float]]]]] = (
        defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    contributor_of: dict[str, str] = {}
    excluded = 0

    for row in rows:
        document_id, scope = row["document_id"], row["scope"]
        if row["group_type"] == args.group_by:
            contributor_of[document_id] = row["group"]
        values = {key: float(row[key]) for key in
                  ("retained", "retained_partial", "spurious",
                   "reference_entities", "hypothesis_entities")}
        if row["condition"] == REAL_CONDITION:
            real[scope][document_id] = values
            continue
        parsed = parse_condition(row["condition"])
        if parsed is None:
            continue
        key = (parsed["generator"], parsed["level"])
        if not args.include_unmatched and (
            document_id, round(parsed["level"], 2), parsed["generator"]
        ) in unmatched:
            excluded += 1
            continue
        simulated[key][scope][document_id].append(values)

    if not real:
        print("no real arm found in the propagation output", file=sys.stderr)
        return 1

    # Documents eligible in EVERY generator arm at a given level. Exclusion is not
    # symmetric -- on the matched arm the clustered generator fails 6 documents the
    # uniform generator reaches, and none the other way -- so an arm-versus-arm
    # comparison on per-arm sets would compare one generator on a strictly easier
    # subset than the other. Restricting to the intersection makes the generator
    # contrast a contrast in generators.
    eligible: dict[tuple[float, str], list[set[str]]] = defaultdict(list)
    for (generator, level), by_scope in simulated.items():
        for scope, by_document in by_scope.items():
            eligible[(level, scope)].append(set(by_document))
    common = {key: set.intersection(*sets) for key, sets in eligible.items()}
    restriction = None
    if args.restrict_documents is not None:
        restriction = {
            line.strip()
            for line in args.restrict_documents.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        common = {key: documents & restriction for key, documents in common.items()}
    per_arm_counts = {
        f"{generator}@{level:.2f}/{scope}": len(by_document)
        for (generator, level), by_scope in simulated.items()
        for scope, by_document in by_scope.items()
    }

    gap_rows: list[dict[str, Any]] = []
    for (generator, level), by_scope in sorted(simulated.items()):
        for scope, by_document in sorted(by_scope.items()):
            for split_name in ("all", "train", "held_out"):
                documents = [
                    d for d in by_document
                    if d in real[scope]
                    and (not args.common_documents or d in common[(level, scope)])
                    and (split_name == "all" or split_of.get(contributor_of.get(d, "")) == split_name)
                ]
                if not documents:
                    continue

                clusters_map: dict[str, list[str]] = defaultdict(list)
                for document in documents:
                    clusters_map[contributor_of.get(document, document)].append(document)
                clusters = [sorted(v) for v in clusters_map.values()]

                for metric, (numerator, denominator) in METRICS.items():
                    real_side = {
                        d: (real[scope][d][numerator], real[scope][d][denominator])
                        for d in documents
                    }
                    sim_side = {}
                    for document in documents:
                        draws = by_document[document]
                        # The reference denominator does not vary across realizations;
                        # if it ever did, averaging numerators against it would be wrong.
                        if denominator == "reference_entities":
                            denominators = {d[denominator] for d in draws}
                            if len(denominators) != 1:  # pragma: no cover
                                raise AssertionError(
                                    f"{document}: reference entity count varies across "
                                    f"realizations {sorted(denominators)}"
                                )
                        sim_side[document] = (
                            sum(d[numerator] for d in draws) / len(draws),
                            sum(d[denominator] for d in draws) / len(draws),
                        )

                    result = paired_clustered_bootstrap(
                        clusters, real_side, sim_side, args.bootstrap_samples,
                        seed_for(generator, level, scope, split_name, metric),
                    )
                    gap_rows.append({
                        "generator": generator,
                        "target_cer": level,
                        "split": split_name,
                        "scope": scope,
                        "metric": metric,
                        "documents": len(documents),
                        "clusters": result["clusters"],
                        "realizations_per_document": len(by_document[documents[0]]),
                        "real": result.get("real"),
                        "simulated": result.get("simulated"),
                        "gap": result["point"],
                        "ci_low": result["ci95"][0] if result["ci95"] else None,
                        "ci_high": result["ci95"][1] if result["ci95"] else None,
                        "excludes_zero": result.get("excludes_zero"),
                    })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gaps_path = args.output_dir / "gaps.csv"
    with open(gaps_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(gap_rows[0]))
        writer.writeheader()
        writer.writerows(gap_rows)

    def headline(generator: str, split: str) -> list[dict[str, Any]]:
        return sorted(
            (r for r in gap_rows
             if r["generator"] == generator and r["split"] == split
             and r["scope"] == "all" and r["metric"] == "retention"),
            key=lambda r: r["target_cer"],
        )

    generators = sorted({r["generator"] for r in gap_rows})

    # Is this the matched experiment, or the fixed-grid noise sweep? The distinction
    # governs whether ANY of these gaps is a matched-error comparison.
    is_matched = sorted({r["target_cer"] for r in gap_rows}) == [MATCHED_LEVEL]

    crossover = {}
    for generator in generators:
        for split in ("all", "held_out"):
            series = headline(generator, split)
            signs = {r["target_cer"]: (1 if r["gap"] > 0 else -1) for r in series if r["gap"] is not None}
            significant = [r for r in series if r["excludes_zero"]]
            crossover[f"{generator}/{split}"] = {
                "gaps_by_level": {f"{r['target_cer']:.2f}": r["gap"] for r in series},
                "signs": {f"{level:.2f}": sign for level, sign in signs.items()},
                "sign_changes": len(set(signs.values())) > 1,
                "levels_excluding_zero": [f"{r['target_cer']:.2f}" for r in significant],
                # A crossover claim needs a sign change AND both ends to be
                # distinguishable from zero; a sign flip between two intervals that
                # both contain zero is noise.
                # A crossover needs a sign change with both ends distinguishable from
                # zero -- and it is only meaningful if each level is itself a matched
                # comparison, which the fixed grid is not.
                "crossover_supported": bool(
                    is_matched
                    and len(set(signs.values())) > 1
                    and len(significant) >= 2
                    and len({1 if r["gap"] > 0 else -1 for r in significant}) > 1
                ),
                "crossover_interpretable": is_matched,
                "sign_change_note": None if is_matched else (
                    "NOT a crossover. Each level compares a simulator at that CER "
                    "against real OCR at its own, unchanged CER (median 0.66). A "
                    "low-CER simulator retains more than real OCR simply because it "
                    "is less corrupted. Testing a crossover would need real OCR at "
                    "several error rates, which this corpus does not provide."
                ),
            }

    ablation = {}
    for split in ("all", "held_out"):
        for level in sorted({r["target_cer"] for r in gap_rows}):
            entry = {}
            for generator in generators:
                match = [r for r in gap_rows
                         if r["generator"] == generator and r["target_cer"] == level
                         and r["split"] == split and r["scope"] == "all"
                         and r["metric"] == "retention"]
                if match:
                    entry[generator] = {"gap": match[0]["gap"], "ci95": [match[0]["ci_low"], match[0]["ci_high"]]}
            if len(entry) >= 2:
                closest = min(entry, key=lambda g: abs(entry[g]["gap"]))
                entry["narrowest_gap"] = closest
            ablation[f"{split}@{level:.2f}"] = entry

    summary = {
        "study": "exchangeability",
        "endpoint": "entity-extraction retention, simulated minus real",
        "design": {
            "kind": "matched" if is_matched else "fixed-grid noise sweep",
            "is_matched_comparison": is_matched,
            "warning": None if is_matched else (
                "THESE GAPS ARE NOT MATCHED COMPARISONS. Every level pits a simulator "
                "calibrated to that level against real OCR at its own unchanged error "
                "rate. Per-document real CER runs 0.22 to 1.52, median 0.66; at the "
                "0.55 level only 10 of 62 documents sit within 0.05 of their real CER, "
                "and at 0.10 none do. Read this as a dose-response curve for the "
                "simulators; the matched-error result comes from a --match-real run."
            ),
        },
        "method": {
            "interval": (
                f"{args.bootstrap_samples} resamples of {args.group_by}s, PAIRED -- one "
                "cluster draw evaluates both arms so shared corpus variance cancels"
            ),
            "clusters": (
                "contributor (15); documents of a drawn contributor move together"
                if args.group_by == "contributor" else
                f"{args.group_by} ({len(set(contributor_of.values()))}); documents of a "
                f"drawn {args.group_by} move together"
            ),
            "realizations": (
                "averaged within document before resampling; replicates of one "
                "generator draw, not independent documents"
            ),
            "unmatched_cells": (
                "excluded" if not args.include_unmatched else "included via --include-unmatched"
            ),
            "unmatched_rows_excluded": excluded,
            "document_set": (
                "intersection of documents eligible in every generator arm"
                if args.common_documents else "per generator arm (NOT comparable across arms)"
            ),
            "documents_eligible_per_arm": per_arm_counts,
            "documents_common_per_level": {
                f"{level:.2f}/{scope}": len(docs) for (level, scope), docs in sorted(common.items())
            },
            "ablation_status": (
                "PARTIAL. The two arms differ in damage PLACEMENT (isolated versus "
                "clustered) while both carry the operation mix fitted from real OCR. "
                "The full 2x2 of the build plan -- CER only, CER+mix, CER+runs, "
                "CER+both -- additionally needs arms carrying a naive, "
                "substitution-dominant mix, which are not built. What is reported "
                "here isolates clustering, not the operation mix."
            ),
            "causal_status": (
                "generator ablation, not causal mediation; the arms differ by "
                "construction in more than the named property"
            ),
        },
        **({} if restriction is None else {"document_restriction": {
            "file": args.restrict_documents.as_posix(),
            "documents": len(restriction),
        }}),
        "central_table": {
            f"{generator}/{split}": [
                {
                    "target_cer": r["target_cer"],
                    "real_retention": r["real"],
                    "simulated_retention": r["simulated"],
                    "gap": r["gap"],
                    "ci95": [r["ci_low"], r["ci_high"]],
                    "excludes_zero": r["excludes_zero"],
                    "documents": r["documents"],
                    "clusters": r["clusters"],
                }
                for r in headline(generator, split)
            ]
            for generator in generators
            for split in ("all", "train", "held_out")
        },
        "crossover": crossover,
        "ablation": ablation,
        "counts": {
            "gap_rows": len(gap_rows),
            "generators": generators,
            "levels": sorted({r["target_cer"] for r in gap_rows}),
            "documents_real": len(real.get("all", {})),
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "study": "exchangeability",
        "git": git_at_start,
        "command_line": sys.argv,
        "arguments": {key: str(value) for key, value in sorted(vars(args).items())},
        "python_packages": dependency_versions(),
        "seeds": {"bootstrap_seed": BOOTSTRAP_SEED},
        "method": summary["method"],
        "inputs": {
            "propagation_per_document_sha256": sha256_file(propagation_csv),
            "calibration_per_document_sha256": sha256_file(calibration_csv),
            "error_structure_summary_sha256": sha256_file(args.error_structure),
        },
        "code_sha256": {
            path.relative_to(ROOT).as_posix(): sha256_file(path)
            for path in (Path(__file__).resolve(),)
        },
        "outputs": {
            "gaps_sha256": sha256_file(gaps_path),
            "summary_sha256": sha256_file(summary_path),
        },
        "counts": summary["counts"],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not is_matched:
        print("\n*** NOT A MATCHED COMPARISON ***")
        print("Each level compares a simulator at that CER against real OCR at its own")
        print("unchanged CER (median 0.66). Read as a dose-response curve; the")
        print("matched-error result comes from --match-real.")
    print(f"\nretention gap (simulated - real), scope=all, {args.bootstrap_samples} paired resamples")
    print(f"excluded {excluded} rows from unmatched calibration cells\n")
    for generator in generators:
        for split in ("all", "held_out"):
            print(f"{generator} / {split}")
            for r in headline(generator, split):
                if r["gap"] is None:
                    continue
                star = "*" if r["excludes_zero"] else " "
                print(f"   CER {r['target_cer']:.2f}  real {r['real']:.4f}  "
                      f"sim {r['simulated']:.4f}  gap {r['gap']:+.4f} "
                      f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {star}")
            block = crossover[f"{generator}/{split}"]
            print(f"   sign changes: {block['sign_changes']}, "
                  f"crossover supported: {block['crossover_supported']}\n")
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
