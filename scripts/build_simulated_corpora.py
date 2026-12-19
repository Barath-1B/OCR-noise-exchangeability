"""Emit the calibrated simulated corpora in the benchmark CSV schema.

Step 4 of the matched-error simulator study (`final/05_BUILD_PLAN.md`). The build
plan is explicit that this step adds no extraction code: it writes documents in the
schema `scripts/run_ocr_propagation.py --benchmark-dir` already consumes, so the
factorial evaluation runs through the same extractor, the same windowing and the
same entity accounting as the real-OCR study.

No text is stored between steps. Step 3 recorded a calibrated `damage_rate` and a
derived seed per cell; this script regenerates the corrupted text from them using
the identical seed function. Regeneration is therefore itself a reproducibility
check: if the generators or their inputs had changed, the realized CER written here
would not match the realized CER step 3 recorded, and `--check` asserts exactly that.

Two conventions matter for the comparison to mean anything.

**`document_id` stays the real AMR id.** `run_ocr_propagation.load_group_map` keys
the contributor map on `pair_id`, so encoding a realization index into the document
id would silently drop every document to a singleton cluster and quietly destroy the
contributor-clustered intervals. The realization is encoded in `condition` instead,
which makes each realization a complete 62-document, 15-contributor corpus -- a
legitimate unit for a clustered bootstrap, rather than 1,240 pseudo-independent rows
pretending to be one.

**Both arms are emitted in normalized text.** The simulated hypotheses are generated
by corrupting `normalize_text(reference)`, so they live in the normalized alphabet.
Emitting the real arm as raw text while the simulated arm is normalized would give
the two arms different reference entity sets, and the retention gap -- the paper's
entire endpoint -- would then partly measure normalization rather than error
structure. So `normalize_text` is applied to the reference and the hypothesis of
every arm, real included.

That is a deliberate departure from `results/ocr_propagation/`, which extracted from
raw text. The real arm's retention here is therefore not required to equal the
published 11.3%, and the difference between them measures the cost of normalization,
not a defect. Both numbers are reported so the difference is visible rather than
buried.

Outputs, in `results/simulated_corpora/`:
  per_document.csv  every arm and realization, in the benchmark schema
  summary.json      cell counts, realized-CER agreement with step 3
  manifest.json     input hashes, git state, code hashes, seed scheme
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_error_structure import CONDITION, read_benchmark  # noqa: E402
from run_simulator_calibration import seed_for  # noqa: E402

from src.pipeline.real_ocr import error_counts, normalize_text  # noqa: E402
from src.provenance import dependency_versions, git_state, sha256_file  # noqa: E402
from src.simulation.generators import ErrorProfile, build_arm  # noqa: E402

#: The real arm's condition label. Step 5 pairs every simulated cell against it.
REAL_CONDITION = "real_ocr"

#: Agreement tolerance between the CER regenerated here and the CER step 3 recorded.
#: Any drift at all means the generators or their inputs moved.
REGENERATION_TOLERANCE = 1e-9


def condition_label(generator: str, target_cer: float, realization: int,
                    target_kind: str = "grid") -> str:
    """Label a cell.

    The matched arm gets a name, not a number: its target is each document's own
    real CER, so there is no single level to put in the label -- and labelling it
    with a rounded number would invite exactly the confusion the matched arm exists
    to avoid.
    """
    if target_kind == "matched":
        return f"{generator}_matched_k{realization:02d}"
    return f"{generator}_cer{round(target_cer * 100):02d}_k{realization:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--calibration-dir", type=Path, default=ROOT / "results" / "simulator_calibration"
    )
    parser.add_argument(
        "--benchmark-dir", type=Path, default=ROOT / "results" / "real_ocr_benchmark"
    )
    parser.add_argument(
        "--error-structure",
        type=Path,
        default=ROOT / "results" / "error_structure" / "summary.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "simulated_corpora")
    parser.add_argument("--condition", default=CONDITION)
    parser.add_argument("--profile-split", default="train")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Assert every regenerated realization reproduces the CER step 3 recorded, "
        "then exit without writing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    git_at_start = git_state(ROOT)

    benchmark_csv = args.benchmark_dir / "per_document.csv"
    benchmark = {r["document_id"]: r for r in read_benchmark(benchmark_csv, args.condition)}

    realizations_csv = args.calibration_dir / "realizations.csv"
    with open(realizations_csv, encoding="utf-8", newline="") as handle:
        realizations = list(csv.DictReader(handle))

    calibration_csv = args.calibration_dir / "per_document.csv"
    with open(calibration_csv, encoding="utf-8", newline="") as handle:
        converged = {
            (r["document_id"], r["target_cer"], r["generator"]): r["converged"] == "True"
            for r in csv.DictReader(handle)
        }

    profile = ErrorProfile.from_summary(args.error_structure, split=args.profile_split)
    generators = {
        arm: build_arm(arm, profile) for arm in {r["generator"] for r in realizations}
    }

    rows: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []

    # The real arm. Same normalization as the simulated arms, so the reference
    # entity set is identical on both sides of every pairing.
    for document_id, row in benchmark.items():
        reference = normalize_text(row["reference"])
        hypothesis = normalize_text(row["hypothesis"])
        counts = error_counts(reference, hypothesis)
        rows.append({
            "condition": REAL_CONDITION,
            "document_id": document_id,
            "reference": reference,
            "hypothesis": hypothesis,
            "cer": counts.cer,
            "wer": counts.wer,
            "generator": "real",
            "target_cer": "",
            "target_kind": "real",
            "realization": "",
            "damage_rate": "",
            "converged": "True",
        })

    for entry in realizations:
        document_id = entry["document_id"]
        generator = generators[entry["generator"]]
        target = float(entry["target_cer"])
        realization = int(entry["realization"])
        damage_rate = float(entry["damage_rate"])
        target_kind = entry.get("target_kind", "grid")

        reference = normalize_text(benchmark[document_id]["reference"])
        seed = seed_for(
            document_id, f"{target:.4f}", entry["generator"], "realization", realization
        )
        if seed != int(entry["seed"]):  # pragma: no cover - guards a seed-scheme change
            raise AssertionError(
                f"seed scheme changed for {document_id}: step 3 recorded {entry['seed']}, "
                f"this run derives {seed}. The corpora would not be the ones calibrated."
            )
        hypothesis = generator.corrupt(reference, damage_rate, random.Random(seed))
        counts = error_counts(reference, hypothesis)

        recorded = float(entry["realized_cer"])
        if abs(counts.cer - recorded) > REGENERATION_TOLERANCE:
            drift.append({
                "document_id": document_id,
                "condition": condition_label(entry["generator"], target, realization, target_kind),
                "step3_cer": recorded,
                "regenerated_cer": counts.cer,
            })

        rows.append({
            "condition": condition_label(entry["generator"], target, realization, target_kind),
            "document_id": document_id,
            "reference": reference,
            "hypothesis": hypothesis,
            "cer": counts.cer,
            "wer": counts.wer,
            "generator": entry["generator"],
            "target_cer": target,
            "target_kind": target_kind,
            "realization": realization,
            "damage_rate": damage_rate,
            "converged": converged[(document_id, entry["target_cer"], entry["generator"])],
        })

    if drift:
        print(f"REGENERATION DRIFT in {len(drift)} of {len(realizations)} realizations:",
              file=sys.stderr)
        for item in drift[:10]:
            print(f"  {item['condition']} {item['document_id']}: "
                  f"step 3 {item['step3_cer']:.10f} vs {item['regenerated_cer']:.10f}",
                  file=sys.stderr)
        return 1

    if args.check:
        print(f"OK: {len(realizations)} realizations reproduce step 3's CER exactly")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_document_path = args.output_dir / "per_document.csv"
    with open(per_document_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    simulated = [r for r in rows if r["condition"] != REAL_CONDITION]
    real = [r for r in rows if r["condition"] == REAL_CONDITION]
    conditions = sorted({r["condition"] for r in simulated})

    summary = {
        "study": "simulated_corpora",
        "source_condition": args.condition,
        "profile_split": args.profile_split,
        "text_space": (
            "normalize_text applied to reference and hypothesis of EVERY arm, real "
            "included, so both sides of a pairing share one reference entity set. "
            "This differs from results/ocr_propagation/, which extracted from raw "
            "text; the real arm's retention here is not required to match it."
        ),
        "condition_scheme": (
            "{generator}_cer{level}_k{realization}; document_id stays the real AMR "
            "pair_id so the contributor map and clustered intervals survive"
        ),
        "regeneration_check": {
            "realizations": len(realizations),
            "drift": len(drift),
            "tolerance": REGENERATION_TOLERANCE,
            "note": "every realization reproduced the CER step 3 recorded",
        },
        "counts": {
            "rows": len(rows),
            "real_documents": len(real),
            "simulated_rows": len(simulated),
            "simulated_conditions": len(conditions),
            "unconverged_rows": sum(1 for r in simulated if not r["converged"]),
        },
        "real_arm": {
            "corpus_cer": sum(r["cer"] * 1 for r in real) / len(real),
            "note": "mean of per-document CER, not the corpus micro-average",
        },
        "by_cell": {
            f"{generator}@{level:.2f}": {
                "rows": len(subset),
                "mean_cer": statistics.fmean(r["cer"] for r in subset),
                "unconverged": sum(1 for r in subset if not r["converged"]),
            }
            for generator in sorted({r["generator"] for r in simulated})
            for level in sorted({float(r["target_cer"]) for r in simulated})
            if (subset := [
                r for r in simulated
                if r["generator"] == generator and float(r["target_cer"]) == level
            ])
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "study": "simulated_corpora",
        "git": git_at_start,
        "command_line": sys.argv,
        "arguments": {key: str(value) for key, value in sorted(vars(args).items())},
        "python_packages": dependency_versions(),
        "seeds": {
            "scheme": "run_simulator_calibration.seed_for, re-derived and asserted "
            "against the seed step 3 recorded for every realization",
        },
        "method": {
            "text_space": summary["text_space"],
            "condition_scheme": summary["condition_scheme"],
            "cer_definition": "src.pipeline.real_ocr.error_counts, as the benchmark uses",
        },
        "inputs": {
            "benchmark_per_document_sha256": sha256_file(benchmark_csv),
            "calibration_per_document_sha256": sha256_file(calibration_csv),
            "calibration_realizations_sha256": sha256_file(realizations_csv),
            "error_structure_summary_sha256": sha256_file(args.error_structure),
        },
        "code_sha256": {
            path.relative_to(ROOT).as_posix(): sha256_file(path)
            for path in (
                Path(__file__).resolve(),
                ROOT / "src" / "simulation" / "generators.py",
                ROOT / "scripts" / "run_simulator_calibration.py",
            )
        },
        "outputs": {
            "per_document_sha256": sha256_file(per_document_path),
            "summary_sha256": sha256_file(summary_path),
        },
        "counts": summary["counts"],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    counts = summary["counts"]
    print(f"\n{counts['rows']} rows: {counts['real_documents']} real + "
          f"{counts['simulated_rows']} simulated across "
          f"{counts['simulated_conditions']} conditions")
    print(f"regeneration: all {len(realizations)} realizations reproduce step 3's CER")
    print(f"unconverged rows carried through (flagged, for step 5 to exclude): "
          f"{counts['unconverged_rows']}")
    for cell, block in summary["by_cell"].items():
        print(f"  {cell:<20} rows {block['rows']:>5}  mean CER {block['mean_cer']:.4f}")
    print(f"\nWrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
