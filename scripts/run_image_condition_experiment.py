"""Controlled image-condition experiment: one engine, one corpus, three renderings.

The three conditions in the main benchmark differ in corpus, modality and engine
at once, so they establish that performance differs across those datasets without
isolating a cause. This does isolate one.

ClinOCR-Bench renders the *same* 56 documents under different artifacts. Verified
before use: all 56 documents pair across `normal`, `handwriting` and `poor` by
template and sample, with byte-identical ground truth in every case. Holding the
engine, the content and the transcripts fixed leaves image condition as the only
variable, which makes the differences paired and interpretable.

One caveat governs how the handwriting arm may be described. ClinOCR's handwriting
subset is *rendered with handwriting fonts*, not written by a person. It is a
controlled proxy for handwriting-like imagery and is not evidence about real
handwriting; the African Medical Records condition remains the only real
handwriting in this project.

Rows are written in the same schema as `run_real_ocr_benchmark.py`, so
`run_ocr_propagation.py --benchmark-dir` consumes this output unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.real_ocr import TesseractEngine, error_counts, normalize_text  # noqa: E402
from src.provenance import dependency_versions, git_state, sha256_file  # noqa: E402

BOOTSTRAP_SEED = 20260906
SUBSETS = ("normal", "handwriting", "poor")
CLINOCR_REPOSITORY = "ClinOCR-Bench/ClinOCR-Bench"
CLINOCR_REVISION = "cb7c0c48a4f3d1c9054fb6548ccef84768983472"

CSV_COLUMNS = [
    "condition", "document_id", "page_count", "line_count",
    "reference_characters", "hypothesis_characters", "character_edits", "cer",
    "reference_words", "hypothesis_words", "word_edits", "wer",
    "exact_match", "elapsed_seconds", "reference", "hypothesis",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clinocr-root", type=Path, default=ROOT / "data" / "ocr_benchmarks" / "clinocr_bench")
    parser.add_argument("--tesseract-exe", type=Path, required=True)
    parser.add_argument("--psm", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "image_conditions")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def load_subsets(root: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for subset in SUBSETS:
        path = root / subset / "test-00000-of-00001.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Download the pinned subset before running:\n"
                f"  huggingface_hub.hf_hub_download('{CLINOCR_REPOSITORY}', "
                f"'{subset}/test-00000-of-00001.parquet', repo_type='dataset', "
                f"revision='{CLINOCR_REVISION}')"
            )
        frame = pd.read_parquet(path)
        frame["pair_key"] = frame["doc_id"].str.replace(f"^{subset}_", "", regex=True)
        frames[subset] = frame
    return frames


def assert_paired(frames: dict[str, pd.DataFrame]) -> list[str]:
    """Refuse to run unless the pairing this design depends on actually holds.

    A paired analysis over documents that are not the same documents is worse
    than an unpaired one, because it looks stronger while being wrong. Checked
    here rather than assumed from the dataset card.
    """
    keys = {subset: set(frame["pair_key"]) for subset, frame in frames.items()}
    shared = sorted(set.intersection(*keys.values()))
    if not shared:
        raise ValueError("No documents are shared across the subsets; pairing is impossible")

    reference = frames["normal"].set_index("pair_key")["ground_truth"]
    for subset in SUBSETS[1:]:
        other = frames[subset].set_index("pair_key")["ground_truth"]
        mismatched = [key for key in shared if reference[key] != other[key]]
        if mismatched:
            raise ValueError(
                f"normal and {subset} disagree on ground truth for {len(mismatched)} "
                f"document(s), e.g. {mismatched[:3]}. The comparison is not paired; "
                f"use template-clustered unpaired comparisons instead."
            )
    return shared


def transcribe(frames: dict[str, pd.DataFrame], shared: Sequence[str], engine: TesseractEngine) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for subset in SUBSETS:
        frame = frames[subset].set_index("pair_key")
        for position, key in enumerate(shared, start=1):
            row = frame.loc[key]
            image = row["image"]
            if not isinstance(image, dict) or not image.get("bytes"):
                raise ValueError(f"Missing embedded image bytes: {subset}/{key}")
            started = time.perf_counter()
            hypothesis = engine.transcribe_bytes(image["bytes"])
            elapsed = time.perf_counter() - started
            reference = str(row["ground_truth"])
            counts = error_counts(reference, hypothesis)
            rows.append({
                "condition": f"clinocr_{subset}",
                "document_id": key,
                "page_count": 1,
                "line_count": None,
                "reference_characters": counts.reference_characters,
                "hypothesis_characters": len(normalize_text(hypothesis)),
                "character_edits": counts.character_edits,
                "cer": counts.cer,
                "reference_words": counts.reference_words,
                "hypothesis_words": len(normalize_text(hypothesis).split()),
                "word_edits": counts.word_edits,
                "wer": counts.wer,
                "exact_match": normalize_text(reference) == normalize_text(hypothesis),
                "elapsed_seconds": elapsed,
                "reference": reference,
                "hypothesis": hypothesis,
                "template": int(row["template"]),
            })
            if position % 20 == 0 or position == len(shared):
                print(f"  {subset} {position}/{len(shared)}", flush=True)
    return rows


def paired_difference(
    left: Sequence[dict], right: Sequence[dict], numerator: str, denominator: str, samples: int
) -> dict[str, Any]:
    """Difference of corpus rates over the same documents, clustered by template.

    Each draw resamples templates once and evaluates both conditions on that same
    draw, so template and content variance cancels and the image condition is what
    remains.
    """
    left_by_key = {r["document_id"]: r for r in left}
    right_by_key = {r["document_id"]: r for r in right}
    shared = sorted(set(left_by_key) & set(right_by_key))

    def ratio(rows):
        total = sum(r[denominator] for r in rows)
        return sum(r[numerator] for r in rows) / total if total else None

    left_point = ratio([left_by_key[k] for k in shared])
    right_point = ratio([right_by_key[k] for k in shared])

    templates: dict[int, list[str]] = {}
    for key in shared:
        templates.setdefault(left_by_key[key]["template"], []).append(key)
    template_ids = list(templates)

    generator = np.random.default_rng(BOOTSTRAP_SEED)
    differences: list[float] = []
    for _ in range(samples):
        picks = generator.integers(0, len(template_ids), size=len(template_ids))
        drawn = [k for index in picks for k in templates[template_ids[index]]]
        left_value = ratio([left_by_key[k] for k in drawn])
        right_value = ratio([right_by_key[k] for k in drawn])
        if left_value is None or right_value is None:
            continue
        differences.append(left_value - right_value)

    low, high = np.quantile(np.asarray(differences), [0.025, 0.975])
    return {
        "design": "paired (identical documents and transcripts, template-clustered)",
        "documents": len(shared),
        "templates": len(template_ids),
        "left": left_point,
        "right": right_point,
        "difference": left_point - right_point,
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
    }


def main() -> int:
    args = parse_args()
    git_at_start = git_state(ROOT)
    frames = load_subsets(args.clinocr_root)
    shared = assert_paired(frames)
    print(f"Pairing verified: {len(shared)} documents with identical transcripts across {len(SUBSETS)} conditions")

    engine = TesseractEngine(args.tesseract_exe, psm=args.psm)
    rows = transcribe(frames, shared, engine)

    by_condition: dict[str, list[dict]] = {}
    for row in rows:
        by_condition.setdefault(row["condition"], []).append(row)

    summary: dict[str, Any] = {
        "_read_this_first": (
            "One engine, one corpus, three renderings of the same 56 documents with "
            "byte-identical transcripts, so image condition is the only variable and "
            "the differences are paired. ClinOCR's handwriting subset is rendered "
            "with handwriting FONTS, not written by a person: it is a controlled "
            "proxy for handwriting-like imagery and is not evidence about real "
            "handwriting."
        ),
        "engine": engine.version(),
        "psm": args.psm,
        "dataset_repository": CLINOCR_REPOSITORY,
        "dataset_revision": CLINOCR_REVISION,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": args.bootstrap_samples,
        "paired_documents": len(shared),
        "conditions": {},
        "paired_differences": {},
    }

    for condition, condition_rows in by_condition.items():
        character_edits = sum(r["character_edits"] for r in condition_rows)
        reference_characters = sum(r["reference_characters"] for r in condition_rows)
        word_edits = sum(r["word_edits"] for r in condition_rows)
        reference_words = sum(r["reference_words"] for r in condition_rows)
        summary["conditions"][condition] = {
            "documents": len(condition_rows),
            "corpus_cer": character_edits / reference_characters,
            "corpus_wer": word_edits / reference_words,
            "median_document_cer": float(np.median([r["cer"] for r in condition_rows])),
            "median_document_wer": float(np.median([r["wer"] for r in condition_rows])),
            "total_elapsed_seconds": sum(r["elapsed_seconds"] for r in condition_rows),
        }

    for subset in SUBSETS[1:]:
        summary["paired_differences"][f"{subset}_minus_normal"] = {
            "cer": paired_difference(
                by_condition[f"clinocr_{subset}"], by_condition["clinocr_normal"],
                "character_edits", "reference_characters", args.bootstrap_samples,
            ),
            "wer": paired_difference(
                by_condition[f"clinocr_{subset}"], by_condition["clinocr_normal"],
                "word_edits", "reference_words", args.bootstrap_samples,
            ),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_document = args.output_dir / "per_document.csv"
    with per_document.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    (args.output_dir / "manifest.json").write_text(json.dumps({
        "study": "image_conditions",
        "git": git_at_start,
        "command_line": sys.argv,
        "arguments": {k: str(v) for k, v in sorted(vars(args).items())},
        "python_packages": dependency_versions(),
        "seeds": {"bootstrap_seed": BOOTSTRAP_SEED},
        "engine": engine.version(),
        "dataset_repository": CLINOCR_REPOSITORY,
        "dataset_revision": CLINOCR_REVISION,
        "inputs": {
            f"clinocr_{s}_sha256": sha256_file(args.clinocr_root / s / "test-00000-of-00001.parquet")
            for s in SUBSETS
        },
        "outputs": {
            "per_document_sha256": sha256_file(per_document),
            "summary_sha256": sha256_file(summary_path),
        },
    }, indent=2), encoding="utf-8")

    print("\nCondition (same engine, same documents, same transcripts):")
    for condition, values in summary["conditions"].items():
        print(f"  {condition:24s} CER {values['corpus_cer']*100:6.2f}%  WER {values['corpus_wer']*100:6.2f}%")
    print("\nPaired differences against normal:")
    for name, block in summary["paired_differences"].items():
        for metric in ("cer", "wer"):
            result = block[metric]
            low, high = result["ci95"]
            flag = "*" if result["excludes_zero"] else " "
            print(
                f"  {name:26s} {metric.upper():3s} {result['difference']*100:+7.2f}pp "
                f"[{low*100:+.2f}, {high*100:+.2f}] {flag}"
            )
    print("\n* interval excludes zero")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
