"""Independently recompute the exchangeability results and assert they hold.

Step 6 of the matched-error simulator study. This script imports **nothing** from
`analyze_exchangeability.py`. The duplication is the entire point: a verifier that
shares a helper with the producer confirms the helper rather than the result, which
is the defect `--verify` had in the propagation study before
`verify_ocr_propagation.py` was written to replace it.

So the arithmetic here is written a second time, deliberately differently: plain
Python accumulation over the raw rows instead of numpy over pre-aggregated cluster
arrays, condition labels re-parsed with `str.split` instead of a regular expression,
and the contributor split re-read from its own artifact rather than taken from the
summary being checked.

What is checked:

  * every point estimate in `gaps.csv` -- real retention, simulated retention, and
    their gap -- recomputed from `results/simulator_propagation/per_document.csv`
  * the gap equals simulated minus real, which catches a sign or ordering slip
  * the reference entity denominator really is constant across realizations, since
    the producer averages numerators against it
  * unmatched calibration cells really are absent from the default run
  * realization counts are what step 3 and step 4 wrote, so no cell silently lost
    or double-counted a draw
  * each interval brackets its own point estimate and is correctly ordered

Bootstrap intervals are not recomputed. They are a seeded random quantity and
re-deriving them here would only re-run the same procedure; what a second
implementation can genuinely check is the point estimates the intervals are built
around, and that each interval is consistent with its point.

Exit status is 0 when everything reproduces and 1 on the first category of
mismatch, with the offending cells printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

#: Recomputed independently; must agree with the producer to this absolute tolerance.
TOLERANCE = 1e-9

#: Level stand-in for the matched arm, whose target is per document. Chosen to equal
#: the producer's sentinel, but written out here rather than imported -- importing it
#: would be the shared dependency this verifier exists to avoid.
MATCHED_LEVEL = -1.0

METRIC_FIELDS = {
    "retention": ("retained", "reference_entities"),
    "retention_partial": ("retained_partial", "reference_entities"),
    "spurious_share": ("spurious", "hypothesis_entities"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def split_condition(condition: str) -> tuple[str, float, int] | None:
    """Re-parse a condition label without a regular expression.

    Deliberately a different mechanism from the producer's, so a change to the
    label scheme cannot pass both implementations by accident.
    """
    parts = condition.split("_")
    if len(parts) != 3 or not parts[2].startswith("k"):
        return None
    try:
        realization = int(parts[2][1:])
    except ValueError:
        return None
    if parts[1] == "matched":
        return parts[0], MATCHED_LEVEL, realization
    if not parts[1].startswith("cer"):
        return None
    try:
        return parts[0], int(parts[1][3:]) / 100, realization
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exchangeability-dir", type=Path, default=ROOT / "results" / "exchangeability"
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
    parser.add_argument(
        "--group-by", choices=("contributor", "template"), default="contributor",
        help="group_type whose rows define clusters and the split; must match the analysis",
    )
    parser.add_argument(
        "--restrict-documents", type=Path,
        help="the same document-id file the analysis was restricted to, if any",
    )
    args = parser.parse_args()

    gaps = read_csv(args.exchangeability_dir / "gaps.csv")
    source = read_csv(args.propagation_dir / "per_document.csv")
    structure = json.loads(args.error_structure.read_text(encoding="utf-8"))

    split_of: dict[str, str] = {}
    for split in ("train", "held_out"):
        for name in structure["contributor_split"][split]:
            split_of[name] = split

    unmatched = {
        (
            r["document_id"],
            r["generator"],
            MATCHED_LEVEL if r.get("target_kind") == "matched"
            else round(float(r["target_cer"]), 2),
        )
        for r in read_csv(args.calibration_dir / "per_document.csv")
        if r["converged"] != "True"
    }

    # Independent index: (condition, scope, document) -> counts, built by plain
    # accumulation rather than the producer's nested defaultdicts.
    contributor: dict[str, str] = {}
    real: dict[tuple[str, str], dict[str, float]] = {}
    sims: dict[tuple[str, float, str, str], list[dict[str, float]]] = {}
    excluded_here = 0

    for row in source:
        scope, document = row["scope"], row["document_id"]
        if row["group_type"] == args.group_by:
            contributor[document] = row["group"]
        counts = {field: float(row[field]) for field in
                  ("retained", "retained_partial", "spurious",
                   "reference_entities", "hypothesis_entities")}
        if row["condition"] == "real_ocr":
            real[(scope, document)] = counts
            continue
        parsed = split_condition(row["condition"])
        if parsed is None:
            continue
        generator, level, _realization = parsed
        # Apply the producer's exclusion rule, implemented here from the calibration
        # artifact rather than taken from the producer. Unmatched cells are legitimately
        # PRESENT in the propagation output -- step 4 emits and evaluates them -- so
        # what has to be verified is that the analysis dropped them, not that they
        # were never generated.
        if (document, generator, round(level, 2)) in unmatched:
            excluded_here += 1
            continue
        sims.setdefault((generator, level, scope, document), []).append(counts)

    # The producer restricts every arm to documents eligible in ALL arms, so that an
    # arm-versus-arm contrast is not also a contrast in document difficulty. Rebuilt
    # here from the same raw rows, by set intersection over arms rather than the
    # producer's defaultdict-of-sets, and applied before anything is recomputed.
    by_level_scope: dict[tuple[float, str], dict[str, set[str]]] = {}
    for (generator, level, scope, document) in sims:
        by_level_scope.setdefault((level, scope), {}).setdefault(generator, set()).add(document)
    common_docs = {
        key: set.intersection(*per_arm.values())
        for key, per_arm in by_level_scope.items()
    }
    if args.restrict_documents is not None:
        allowed: set[str] = set()
        with open(args.restrict_documents, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    allowed.add(line.strip())
        for key in common_docs:
            common_docs[key] = {d for d in common_docs[key] if d in allowed}
    restricted = {
        key: value for key, value in sims.items()
        if key[3] in common_docs[(key[1], key[2])]
    }
    dropped_by_restriction = len(sims) - len(restricted)
    sims = restricted

    failures: dict[str, list[str]] = {
        "point_estimates": [],
        "gap_identity": [],
        "denominator_varies": [],
        "exclusion_disagrees": [],
        "realization_count": [],
        "interval_shape": [],
    }

    # The producer records how many rows it dropped; this verifier counted its own
    # independently. They must agree, or the two are analysing different data.
    summary = json.loads(
        (args.exchangeability_dir / "summary.json").read_text(encoding="utf-8")
    )
    stated_excluded = summary["method"]["unmatched_rows_excluded"]
    if stated_excluded != excluded_here:
        failures["exclusion_disagrees"].append(
            f"analysis excluded {stated_excluded} rows, verifier excluded {excluded_here}"
        )
    stated_set = summary["method"].get("document_set", "")
    if "intersection" not in stated_set:
        failures["exclusion_disagrees"].append(
            f"analysis reports document_set={stated_set!r}; this verifier assumes the "
            "common-document restriction and cannot check a per-arm run"
        )
    stated_common = summary["method"].get("documents_common_per_level", {})
    for (level, scope), docs in sorted(common_docs.items()):
        key = f"{level:.2f}/{scope}"
        if key in stated_common and stated_common[key] != len(docs):
            failures["exclusion_disagrees"].append(
                f"{key}: analysis says {stated_common[key]} common documents, "
                f"verifier counts {len(docs)}"
            )
    if unmatched and excluded_here == 0:
        failures["exclusion_disagrees"].append(
            f"calibration reports {len(unmatched)} unmatched cells but nothing was "
            "excluded; the exclusion key is not matching the condition labels"
        )

    for row in gaps:
        generator = row["generator"]
        level = round(float(row["target_cer"]), 2)
        scope, metric, split = row["scope"], row["metric"], row["split"]
        numerator, denominator = METRIC_FIELDS[metric]
        label = f"{generator}@{level:.2f}/{split}/{scope}/{metric}"

        documents = [
            document for (g, lv, sc, document) in sims
            if g == generator and round(lv, 2) == level and sc == scope
            and (scope, document) in real
            and (split == "all" or split_of.get(contributor.get(document, "")) == split)
        ]
        if not documents:
            continue

        real_num = real_den = sim_num = sim_den = 0.0
        for document in documents:
            draws = sims[(generator, level, scope, document)]
            if denominator == "reference_entities":
                distinct = {d[denominator] for d in draws}
                if len(distinct) != 1:
                    failures["denominator_varies"].append(f"{label} {document}: {sorted(distinct)}")
            expected = int(row["realizations_per_document"])
            if len(draws) != expected:
                failures["realization_count"].append(
                    f"{label} {document}: {len(draws)} draws, header says {expected}"
                )
            real_num += real[(scope, document)][numerator]
            real_den += real[(scope, document)][denominator]
            sim_num += sum(d[numerator] for d in draws) / len(draws)
            sim_den += sum(d[denominator] for d in draws) / len(draws)

        if real_den <= 0 or sim_den <= 0:
            continue
        recomputed_real = real_num / real_den
        recomputed_sim = sim_num / sim_den
        recomputed_gap = recomputed_sim - recomputed_real

        for name, stated_text, recomputed in (
            ("real", row["real"], recomputed_real),
            ("simulated", row["simulated"], recomputed_sim),
            ("gap", row["gap"], recomputed_gap),
        ):
            if stated_text in ("", "None"):
                continue
            stated = float(stated_text)
            if abs(stated - recomputed) > TOLERANCE:
                failures["point_estimates"].append(
                    f"{label} {name}: stated {stated:.10f}, recomputed {recomputed:.10f}"
                )

        if row["real"] not in ("", "None") and row["gap"] not in ("", "None"):
            if abs((float(row["simulated"]) - float(row["real"])) - float(row["gap"])) > TOLERANCE:
                failures["gap_identity"].append(label)

        if row["ci_low"] not in ("", "None"):
            low, high, point = float(row["ci_low"]), float(row["ci_high"]), float(row["gap"])
            if low > high:
                failures["interval_shape"].append(f"{label}: inverted [{low}, {high}]")
            elif not (low <= point <= high):
                failures["interval_shape"].append(
                    f"{label}: point {point:.6f} outside [{low:.6f}, {high:.6f}]"
                )

    if not sims:
        print("FAILED: no simulated conditions parsed from the propagation output; "
              "the label scheme changed and this verifier checked nothing",
              file=sys.stderr)
        return 1

    total = sum(len(v) for v in failures.values())
    print(f"verified {len(gaps)} gap rows against {len(source)} propagation rows "
          f"({len(sims)} simulated cells after restriction, {len(real)} real; "
          f"{dropped_by_restriction} cells dropped as not common to every arm)")
    for category, items in failures.items():
        if items:
            print(f"\n{category}: {len(items)}")
            for item in items[:10]:
                print(f"  {item}")
            if len(items) > 10:
                print(f"  ... and {len(items) - 10} more")

    if total:
        print(f"\nFAILED: {total} mismatches")
        return 1
    print(f"\nOK: every point estimate reproduces, gaps are consistent, "
          f"denominators are constant across realizations, {excluded_here} rows from "
          f"{len(unmatched)} unmatched cells were excluded by both implementations, "
          f"and every interval brackets its point")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
