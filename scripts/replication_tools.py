"""Helpers for the overnight W14 replication batch (`scripts/run_replication_overnight.sh`).

Nothing here measures anything new. It selects documents, compares a re-run against
committed rows, applies the pre-registered decision rule
(`results/replication/DECISION_RULE.md`) to finished `gaps.csv` files, and writes
`results/replication/SUMMARY.md`. Each subcommand exits non-zero on failure so the
runner can stop on it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
REPLICATION = ROOT / "results" / "replication"

csv.field_size_limit(1 << 30)

#: The four arms every setting must report for the decision rule to apply.
ARMS = ("uniform-naive", "uniform-fitted", "clustered-naive", "clustered-fitted")

#: TrOCR's web-boilerplate hallucinations (audit W3), counted in other engines' output.
BOILERPLATE_MARKERS = ("1961", "navigation menu", "download as pdf")

#: The reference row and the five replication settings, in report order.
SETTINGS = (
    {"name": "reference", "engine": "TrOCR-large-handwritten", "corpus": "AMR handwritten",
     "extractor": "d4data/biomedical-ner-all", "benchmark": "results/real_ocr_benchmark",
     "condition": "handwritten_clinical", "exchangeability": "results/exchangeability_matched"},
    {"name": "amr_tesseract", "engine": "Tesseract 5.5", "corpus": "AMR handwritten",
     "extractor": "d4data/biomedical-ner-all",
     "benchmark": "results/real_ocr_baselines/tesseract_handwritten",
     "condition": "handwritten_clinical"},
    {"name": "second_extractor", "engine": "TrOCR-large-handwritten", "corpus": "AMR handwritten",
     "extractor": "samrawal/bert-base-uncased_clinical-ner",
     "benchmark": "results/real_ocr_benchmark", "condition": "handwritten_clinical"},
    {"name": "clinocr_poor", "engine": "Tesseract 5.5", "corpus": "ClinOCR poor-quality print",
     "extractor": "d4data/biomedical-ner-all", "benchmark": "results/image_conditions",
     "condition": "clinocr_poor"},
    {"name": "clinocr_handwriting", "engine": "Tesseract 5.5",
     "corpus": "ClinOCR handwriting-font", "extractor": "d4data/biomedical-ner-all",
     "benchmark": "results/image_conditions", "condition": "clinocr_handwriting"},
    {"name": "clinocr_normal", "engine": "Tesseract 5.5", "corpus": "ClinOCR normal print",
     "extractor": "d4data/biomedical-ner-all", "benchmark": "results/image_conditions",
     "condition": "clinocr_normal"},
)

#: AMR x Tesseract is expected to keep about 50 of 62 documents (from its CER distribution).
EXPECTED_TESSERACT_COMMON = (45, 55)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------- #
# decision rule
# --------------------------------------------------------------------------- #
def pooled_rows(gap_rows: Iterable[dict[str, str]], split: str = "all") -> dict[str, dict[str, str]]:
    """arm -> the strict-retention, scope-all gap row for one split."""
    return {
        r["generator"]: r for r in gap_rows
        if r["split"] == split and r["scope"] == "all" and r["metric"] == "retention"
    }


def verdict(gap_rows: Iterable[dict[str, str]]) -> str:
    """The pre-registered verdict on the pooled split (DECISION_RULE.md).

    HOLDS     all four pooled CIs exclude zero with simulated < real
    VANISHES  all four pooled CIs include zero
    MIXED     anything else, including an interval that excludes zero the other way
    INCOMPLETE fewer than four arms reported, so the rule cannot be applied
    """
    rows = pooled_rows(gap_rows)
    if any(arm not in rows or rows[arm]["ci_low"] in ("", "None") for arm in ARMS):
        return "INCOMPLETE"
    intervals = [(float(rows[a]["ci_low"]), float(rows[a]["ci_high"])) for a in ARMS]
    if all(high < 0 for _low, high in intervals):
        return "HOLDS"
    if all(low <= 0 <= high for low, high in intervals):
        return "VANISHES"
    return "MIXED"


# --------------------------------------------------------------------------- #
# document selection and regression comparison
# --------------------------------------------------------------------------- #
def common_documents(calibration_csv: Path) -> list[str]:
    """Documents every arm calibrated within tolerance -- the common-document rule."""
    converged: dict[str, set[str]] = {}
    arms: set[str] = set()
    for row in read_csv(calibration_csv):
        arms.add(row["generator"])
        if row["converged"] == "True":
            converged.setdefault(row["document_id"], set()).add(row["generator"])
    return sorted(d for d, ok in converged.items() if ok == arms)


def template_split(templates: Sequence[int], seed: int = 20260906, held_out: int = 3) -> dict:
    """The fixed ClinOCR template split: `held_out` templates drawn with a seeded RNG."""
    held = sorted(random.Random(seed).sample(sorted(templates), held_out))
    return {
        "train": [str(t) for t in sorted(templates) if t not in held],
        "held_out": [str(t) for t in held],
    }


def subset_rows(
    src: Path, out: Path, documents: Sequence[str],
    condition: str | None = None, condition_suffixes: Sequence[str] = (),
) -> int:
    """Write the rows of `src` for `documents` (optionally one condition, or only
    conditions ending in one of `condition_suffixes` plus the real arm) to `out`."""
    wanted = set(documents)
    rows = []
    with open(src, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        for row in reader:
            if row["document_id"] not in wanted:
                continue
            if condition is not None and row["condition"] != condition:
                continue
            if condition_suffixes and row["condition"] != "real_ocr" and not any(
                row["condition"].endswith(suffix) for suffix in condition_suffixes
            ):
                continue
            rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def compare_rows(
    new_csv: Path, committed_csv: Path, key: Sequence[str], fields: Sequence[str] | None = None,
) -> list[str]:
    """Every row of `new_csv` must equal the committed row with the same key.

    Compared as the strings written to disk, so a float that moved in its last digit
    is a mismatch. Returns the mismatches; empty means the re-run reproduced.
    """
    committed = {tuple(r[k] for k in key): r for r in read_csv(committed_csv)}
    problems: list[str] = []
    new_rows = read_csv(new_csv)
    if not new_rows:
        return [f"{new_csv} has no rows"]
    for row in new_rows:
        ident = tuple(row[k] for k in key)
        reference = committed.get(ident)
        if reference is None:
            problems.append(f"{ident}: absent from {committed_csv}")
            continue
        for field in fields or row.keys():
            if row[field] != reference[field]:
                problems.append(f"{ident}.{field}: re-run {row[field]!r} vs committed {reference[field]!r}")
    return problems


def same_text(left: Path, right: Path) -> bool:
    """Byte-identical up to line endings (committed *.json are checked out LF, a
    fresh Windows write is CRLF)."""
    def normalized(path: Path) -> bytes:
        return path.read_bytes().replace(b"\r\n", b"\n")
    return normalized(left) == normalized(right)


def smoke_documents(benchmark_csv: Path, condition: str, groups: dict[str, str], n: int = 5) -> list[str]:
    """`n` documents from distinct groups whose real CER is moderate (0.15-0.60), so
    every arm can be calibrated and the smoke run exercises every stage."""
    rows = [r for r in read_csv(benchmark_csv) if r["condition"] == condition]
    rows.sort(key=lambda r: (abs(float(r["cer"]) - 0.4), r["document_id"]))
    chosen: list[str] = []
    seen: set[str] = set()
    for row in rows:
        group = groups.get(row["document_id"])
        if group is None or group in seen or not 0.15 <= float(row["cer"]) <= 0.60:
            continue
        chosen.append(row["document_id"])
        seen.add(group)
        if len(chosen) == n:
            break
    return sorted(chosen)


def boilerplate_counts(benchmark_csv: Path, condition: str = "handwritten_clinical") -> dict:
    hypotheses = [r["hypothesis"].lower() for r in read_csv(benchmark_csv) if r["condition"] == condition]
    counts = {marker: sum(h.count(marker) for h in hypotheses) for marker in BOILERPLATE_MARKERS}
    affected = sum(1 for h in hypotheses if any(marker in h for marker in BOILERPLATE_MARKERS))
    return {"documents": len(hypotheses), "documents_with_marker": affected, "counts": counts}


# --------------------------------------------------------------------------- #
# SUMMARY.md
# --------------------------------------------------------------------------- #
def median_cer(benchmark_dir: Path, condition: str) -> float | None:
    path = benchmark_dir / "per_document.csv"
    if not path.is_file():
        return None
    values = [float(r["cer"]) for r in read_csv(path) if r["condition"] == condition]
    return statistics.median(values) if values else None


def _pct(value: str | float | None) -> str:
    if value in (None, "", "None"):
        return "--"
    return f"{100 * float(value):.1f}%"


def _gap(row: dict[str, str] | None) -> str:
    if row is None or row["gap"] in ("", "None"):
        return "--"
    return (f"{100 * float(row['gap']):+.1f} "
            f"({100 * float(row['ci_low']):+.1f}, {100 * float(row['ci_high']):+.1f})")


def exchangeability_dir(setting: dict, replication: Path) -> Path:
    if "exchangeability" in setting:
        return ROOT / setting["exchangeability"]
    return replication / setting["name"] / "exchangeability"


def setting_row(setting: dict, replication: Path, split: str = "all") -> list[str] | None:
    directory = exchangeability_dir(setting, replication)
    if not (directory / "gaps.csv").is_file():
        return None
    gap_rows = read_csv(directory / "gaps.csv")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    rows = pooled_rows(gap_rows, split)
    any_row = next(iter(rows.values()), None)
    common = summary["method"]["documents_common_per_level"].get("-1.00/all", "--")
    docs = f"{summary['counts']['documents_real']} / {any_row['documents'] if any_row else common}"
    cer = median_cer(ROOT / setting["benchmark"], setting["condition"])
    return [
        setting["name"], setting["engine"], setting["corpus"], setting["extractor"], docs,
        f"{cer:.3f}" if cer is not None else "--",
        _pct(any_row["real"] if any_row else None),
        *[_pct(rows[a]["simulated"]) if a in rows else "--" for a in ARMS],
        *[_gap(rows.get(a)) for a in ARMS],
        verdict(gap_rows) if split == "all" else "(not decisive)",
    ]


def write_summary(replication: Path = REPLICATION) -> Path:
    header = (["setting", "engine", "corpus", "extractor", "docs total / common", "median CER",
               "real retention"] + [f"{a} retention" for a in ARMS]
              + [f"{a} gap pp (95% CI)" for a in ARMS] + ["verdict"])

    def table(split: str) -> list[str]:
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for setting in SETTINGS:
            row = setting_row(setting, replication, split)
            if row is None:
                row = [setting["name"], setting["engine"], setting["corpus"], setting["extractor"]] + \
                    ["--"] * (len(header) - 5) + ["NOT RUN / FAILED"]
            lines.append("| " + " | ".join(row) + " |")
        return lines

    out = [
        "# W14 replication across settings",
        "",
        "Draft of the paper's \"Replication across settings\" table. Verdicts apply the",
        "pre-registered rule in `DECISION_RULE.md` to the pooled split only. Gaps are",
        "simulated minus real strict retention, in percentage points, with paired",
        "cluster-bootstrap 95% intervals (10,000 resamples, seed 20260906).",
        "",
        "## Pooled split (decides the verdict)",
        "",
        *table("all"),
        "",
        "## Held-out split (reported, not decisive: 5 contributors or 3 templates)",
        "",
        *table("held_out"),
        "",
    ]

    tesseract = replication / "amr_tesseract" / "exchangeability" / "summary.json"
    if tesseract.is_file():
        common = json.loads(tesseract.read_text(encoding="utf-8"))["method"][
            "documents_common_per_level"].get("-1.00/all")
        low, high = EXPECTED_TESSERACT_COMMON
        flag = "" if common is not None and low <= common <= high else (
            f"  **FLAG: outside the expected {low}-{high}.**")
        out += [f"AMR x Tesseract common documents: {common} (expected about 50).{flag}", ""]

    pair = replication / "amr_tesseract" / "engine_pair"
    if (pair / "trocr" / "gaps.csv").is_file() and (pair / "tesseract" / "gaps.csv").is_file():
        documents = (pair / "documents.txt").read_text(encoding="utf-8").split()
        out += ["## Engine pair: TrOCR vs Tesseract on identical AMR documents", "",
                f"{len(documents)} documents common to both engines' arms.", "",
                "| engine | real retention | " + " | ".join(f"{a} gap pp (95% CI)" for a in ARMS)
                + " | verdict |", "|" + "---|" * (len(ARMS) + 3)]
        for engine in ("trocr", "tesseract"):
            gap_rows = read_csv(pair / engine / "gaps.csv")
            rows = pooled_rows(gap_rows)
            real = next(iter(rows.values()))["real"] if rows else None
            out.append(f"| {engine} | {_pct(real)} | "
                       + " | ".join(_gap(rows.get(a)) for a in ARMS) + f" | {verdict(gap_rows)} |")
        out.append("")

    boilerplate = boilerplate_counts(ROOT / "results/real_ocr_baselines/tesseract_handwritten/per_document.csv")
    out += ["## TrOCR boilerplate markers in Tesseract transcripts", "",
            f"{boilerplate['documents_with_marker']} of {boilerplate['documents']} documents; "
            + ", ".join(f"`{k}` {v}" for k, v in boilerplate["counts"].items()), ""]

    verification = []
    for setting in SETTINGS[1:]:
        ok = (replication / setting["name"] / "exchangeability" / "verify.ok").is_file()
        verification.append(f"- {setting['name']}: {'verifier OK' if ok else 'NOT VERIFIED'}")
    out += ["## Independent verifier", "", *verification, ""]

    path = replication / "SUMMARY.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("common-docs", help="intersection of all-arm-converged documents")
    p.add_argument("calibration_csv", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("subset", help="write a document subset of a benchmark-schema CSV")
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--documents", nargs="+", required=True)
    p.add_argument("--condition")
    p.add_argument("--condition-suffix", nargs="*", default=[])

    p = sub.add_parser("compare", help="re-run rows must equal committed rows")
    p.add_argument("new_csv", type=Path)
    p.add_argument("committed_csv", type=Path)
    p.add_argument("--key", nargs="+", required=True)
    p.add_argument("--fields", nargs="*")

    p = sub.add_parser("same-text", help="files identical up to line endings")
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)

    p = sub.add_parser("smoke-docs", help="pick smoke documents from distinct groups")
    p.add_argument("benchmark_csv", type=Path)
    p.add_argument("--condition", required=True)
    p.add_argument("--group-by", choices=("contributor", "template"), required=True)
    p.add_argument("--n", type=int, default=5)

    p = sub.add_parser("regression-docs", help="calibration regression documents")
    p.add_argument("calibration_csv", type=Path)

    p = sub.add_parser("model-docs", help="model regression documents: longest and a median one")
    p.add_argument("corpora_csv", type=Path)

    p = sub.add_parser("same-split", help="two error structures share one contributor split")
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)

    p = sub.add_parser("sha-matches", help="a file's sha256 equals one recorded in a manifest")
    p.add_argument("file", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("key", help="dotted path inside the manifest, e.g. outputs.per_document_sha256")

    p = sub.add_parser("counts", help="documents total/common of an exchangeability run")
    p.add_argument("exchangeability_dir", type=Path)

    sub.add_parser("fetch-models", help="download the pinned extractor snapshots")

    p = sub.add_parser("summary", help="write results/replication/SUMMARY.md")
    p.add_argument("--replication-dir", type=Path, default=REPLICATION)

    args = parser.parse_args(argv)

    if args.command == "common-docs":
        sets = [set(common_documents(path)) for path in args.calibration_csv]
        documents = sorted(set.intersection(*sets))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(documents) + "\n", encoding="utf-8")
        print(f"{len(documents)} common documents -> {args.out}")
        return 0 if documents else 1

    if args.command == "subset":
        written = subset_rows(args.src, args.out, args.documents, args.condition, args.condition_suffix)
        print(f"{written} rows -> {args.out}")
        return 0 if written else 1

    if args.command == "compare":
        problems = compare_rows(args.new_csv, args.committed_csv, args.key, args.fields)
        for line in problems[:20]:
            print(f"  MISMATCH {line}")
        print("OK: re-run reproduces the committed rows" if not problems
              else f"FAILED: {len(problems)} mismatches")
        return 1 if problems else 0

    if args.command == "same-text":
        same = same_text(args.left, args.right)
        print(f"{'OK: identical' if same else 'FAILED: differ'}: {args.left} vs {args.right}")
        return 0 if same else 1

    if args.command == "smoke-docs":
        sys.path.insert(0, str(ROOT / "scripts"))
        from analyze_error_structure import CLINOCR_PARQUET, read_groups

        groups = read_groups(
            args.group_by,
            ROOT / "data" / "ocr_benchmarks" / "african_medical_records" / "metadata.csv",
            CLINOCR_PARQUET,
        )
        print(" ".join(smoke_documents(args.benchmark_csv, args.condition, groups, args.n)))
        return 0

    if args.command == "regression-docs":
        rows = read_csv(args.calibration_csv)
        common = common_documents(args.calibration_csv)
        unmatched_below_one = sorted({
            r["document_id"] for r in rows
            if r["converged"] != "True" and float(r["target_cer"]) < 0.9
        })
        print(" ".join(common[:2] + unmatched_below_one[:1]))
        return 0

    if args.command == "model-docs":
        rows = [r for r in read_csv(args.corpora_csv) if r["condition"] == "real_ocr"]
        rows.sort(key=lambda r: (len(r["reference"]), r["document_id"]))
        print(" ".join(sorted({rows[-1]["document_id"], rows[len(rows) // 2]["document_id"]})))
        return 0

    if args.command == "same-split":
        left = json.loads(args.left.read_text(encoding="utf-8"))["contributor_split"]
        right = json.loads(args.right.read_text(encoding="utf-8"))["contributor_split"]
        same = all(sorted(left[s]) == sorted(right[s]) for s in ("train", "held_out"))
        print("OK: identical contributor split" if same else "FAILED: contributor split differs")
        return 0 if same else 1

    if args.command == "sha-matches":
        recorded = json.loads(args.manifest.read_text(encoding="utf-8"))
        for part in args.key.split("."):
            recorded = recorded[part]
        actual = hashlib.sha256(args.file.read_bytes()).hexdigest()
        print(f"{'OK' if actual == recorded else 'FAILED'}: {args.file} sha256 {actual[:12]} "
              f"vs recorded {recorded[:12]} ({args.manifest}:{args.key})")
        return 0 if actual == recorded else 1

    if args.command == "counts":
        summary = json.loads((args.exchangeability_dir / "summary.json").read_text(encoding="utf-8"))
        common = summary["method"]["documents_common_per_level"].get("-1.00/all")
        print(f"documents total={summary['counts']['documents_real']} common={common} "
              f"per_arm={json.dumps(summary['method']['documents_eligible_per_arm'])}")
        return 0

    if args.command == "fetch-models":
        from huggingface_hub import snapshot_download

        pins = (
            ("d4data/biomedical-ner-all", "015a4050c9ac99722e61c547aa9b4282bcbedc7f",
             ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
              "vocab.txt", "model.safetensors"]),
            ("samrawal/bert-base-uncased_clinical-ner", "5db48a44e7e04d9b0e95b8209c0e4b0f4c29cc6d",
             ["config.json", "vocab.txt", "tokenizer_config.json", "pytorch_model.bin", "LICENSE",
              "README.md"]),
        )
        missing_any = False
        for repo, revision, patterns in pins:
            # max_workers=1: without symlink privilege (Windows, no Developer Mode)
            # huggingface_hub falls back to copying, but parallel workers raced past
            # that check and died on os.symlink (WinError 1314), leaving config.json
            # out of the snapshot. One worker applies the fallback to every file.
            path = Path(snapshot_download(
                repo, revision=revision, allow_patterns=patterns, max_workers=1
            ))
            missing = [name for name in patterns if not (path / name).is_file()]
            print(f"{repo}@{revision[:8]} -> {path}"
                  + (f"  MISSING {missing}" if missing else "  complete"))
            missing_any = missing_any or bool(missing)
        return 1 if missing_any else 0

    if args.command == "summary":
        print(f"wrote {write_summary(args.replication_dir)}")
        return 0

    return 2  # pragma: no cover - argparse rejects unknown commands


if __name__ == "__main__":
    raise SystemExit(main())
