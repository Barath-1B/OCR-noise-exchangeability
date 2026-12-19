"""Analysis 7 (post hoc): is the gap robust to CER inflated by off-page TrOCR text?

The matched-error study calibrates every simulator arm to the document's real
TrOCR CER. In 50 of 62 transcripts TrOCR emits off-page text (web/scanner
boilerplate, 35.5% of all aligned insertions; see boilerplate.py for the exact
rule). That text inflates the CER the simulators are asked to reach. Here the
matching CER is recomputed with those boilerplate lines removed, the four arms
are re-calibrated to it with the paper's own scripts and settings, the same
extractor is re-run, and the gap is recomputed with the same paired
contributor-clustered bootstrap.

What changes and what does not:
  * changed: only the per-document TARGET CER given to the calibration search;
  * unchanged: the real-OCR arm text (raw TrOCR, boilerplate included, so real
    retention is the paper's), the error profile (fitted mix and run lengths from
    results/error_structure), tolerance 0.01, 20 realizations, the seed scheme
    (seed = crc32(document|target|generator|...) XOR 20260907; documents whose
    target is unchanged get exactly the paper's realizations), the extractor
    (d4data/biomedical-ner-all @ 015a4050, windowed), 10,000 bootstrap resamples,
    bootstrap seed 20260906;
  * no OCR is run. The saved TrOCR transcripts in results/real_ocr_benchmark are used.

Steps (each writes only under posthoc_analyses/output/<run>/analysis7/):
  selfcheck   re-run analyze_exchangeability on the ORIGINAL saved inputs and
              require gaps.csv to match results/exchangeability_matched/gaps.csv
  prepare     adjusted benchmark CSV + per-document CER table
  calibrate   scripts/run_simulator_calibration.py --match-real on the adjusted CSV
  corpora     scripts/build_simulated_corpora.py (real arm = original transcripts)
  propagate   scripts/run_ocr_propagation.py --extractors transformer  (the long step)
  exchange    scripts/analyze_exchangeability.py on (a) the new common document set
              and (b) the paper's original 47 documents
  report      reproduction checks + SUMMARY.md / summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import boilerplate  # noqa: E402
from _common import PY, guard_output, is_done, log, mark_done, run  # noqa: E402

csv.field_size_limit(2**31 - 1)
R = ROOT / "results"
S = ROOT / "scripts"
ARMS = ("uniform-naive", "uniform-fitted", "clustered-naive", "clustered-fitted")
ORIG = {
    "benchmark": R / "real_ocr_benchmark" / "per_document.csv",
    "calibration": R / "simulator_calibration_matched" / "per_document.csv",
    "propagation": R / "simulator_propagation_matched" / "per_document.csv",
    "gaps": R / "exchangeability_matched" / "gaps.csv",
    "error_structure": R / "error_structure" / "summary.json",
    "metadata": ROOT / "data" / "ocr_benchmarks" / "african_medical_records" / "metadata.csv",
}
STEPS = ("selfcheck", "prepare", "calibrate", "corpora", "propagate", "exchange", "report")
SMOKE_DOCS = ("AMR_002", "AMR_004", "AMR_024")  # 2 with boilerplate, 1 without, all in the 47


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    guard_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def original_common47() -> list[str]:
    conv = defaultdict(dict)
    for r in boilerplate.read_csv(ORIG["calibration"]):
        conv[r["document_id"]][r["generator"]] = r["converged"] == "True"
    return sorted(d for d, v in conv.items() if all(v.get(a, False) for a in ARMS))


def gaps_key(rows):
    return {(r["generator"], r["target_cer"], r["split"], r["scope"], r["metric"]): r for r in rows}


def compare_gaps(a_path: Path, b_path: Path, tol: float = 1e-12) -> list[str]:
    a, b = gaps_key(boilerplate.read_csv(a_path)), gaps_key(boilerplate.read_csv(b_path))
    problems = []
    if set(a) != set(b):
        problems.append(f"different rows: {sorted(set(a) ^ set(b))[:5]}")
    for k in set(a) & set(b):
        for col in ("documents", "clusters", "real", "simulated", "gap", "ci_low", "ci_high"):
            x, y = a[k][col], b[k][col]
            if x == y:
                continue
            try:
                if abs(float(x) - float(y)) <= tol:
                    continue
            except ValueError:
                pass
            problems.append(f"{k} {col}: {x} vs {y}")
    return problems


def filter_propagation(src: Path, dst: Path, docs: set[str]) -> int:
    guard_output(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(src, encoding="utf-8", newline="") as fi, open(dst, "w", encoding="utf-8", newline="") as fo:
        r = csv.DictReader(fi)
        w = csv.DictWriter(fo, fieldnames=r.fieldnames)
        w.writeheader()
        for row in r:
            if row["document_id"] in docs:
                w.writerow(row)
                n += 1
    return n


# --------------------------------------------------------------------------- steps
def step_selfcheck(out: Path) -> None:
    d = out / "selfcheck_original"
    run([PY, S / "analyze_exchangeability.py", "--propagation-dir", ORIG["propagation"].parent,
         "--calibration-dir", ORIG["calibration"].parent, "--output-dir", d / "exchangeability"],
        "selfcheck: re-run published exchangeability on saved inputs")
    probs = compare_gaps(d / "exchangeability" / "gaps.csv", ORIG["gaps"])
    if probs:
        for p in probs[:20]:
            log(f"  selfcheck mismatch: {p}")
        raise RuntimeError("self-check failed: this environment does not reproduce the published gaps.csv")
    # the 'restrict to the original 47' mechanism must also reproduce it
    n = filter_propagation(ORIG["propagation"], d / "propagation_orig47" / "per_document.csv",
                           set(original_common47()))
    run([PY, S / "analyze_exchangeability.py", "--propagation-dir", d / "propagation_orig47",
         "--calibration-dir", ORIG["calibration"].parent, "--output-dir", d / "exchangeability_orig47"],
        f"selfcheck: original-47 filter ({n} rows)")
    probs = compare_gaps(d / "exchangeability_orig47" / "gaps.csv", ORIG["gaps"])
    if probs:
        for p in probs[:20]:
            log(f"  selfcheck mismatch: {p}")
        raise RuntimeError("self-check failed: the original-47 restriction does not reproduce gaps.csv")
    log("selfcheck OK: published gaps.csv reproduced to 1e-12 (both routes)")


def step_prepare(out: Path, smoke: bool) -> None:
    bench = boilerplate.load_benchmark(ORIG["benchmark"])
    rule = boilerplate.detect(bench)  # fitted on all 62, also in smoke mode
    rows = boilerplate.per_document(bench, rule)
    ins_bp = sum(r["insertions_in_boilerplate"] for r in rows)
    ins = sum(r["insertions"] for r in rows)
    log(f"boilerplate: {sum(1 for r in rows if r['boilerplate_lines'])} of {len(rows)} documents, "
        f"{ins_bp}/{ins} = {100 * ins_bp / ins:.1f}% of insertions (paper: 50 of 62, 35.5%)")
    if sum(1 for r in rows if r["boilerplate_lines"]) != 50 or abs(ins_bp / ins - 0.355) > 0.0006:
        raise RuntimeError("boilerplate rule does not reproduce the paper's 50 docs / 35.5%")
    orig47 = set(original_common47())
    for r in rows:
        r["in_original_47"] = r["document_id"] in orig47
        r["target_changed"] = abs(r["cer_adjusted"] - r["cer_original"]) > 1e-12
    keep = set(SMOKE_DOCS) if smoke else set(bench)
    write_csv(out / "cer_adjustment.csv", rows)
    (out / "boilerplate_lines.json").write_text(json.dumps(
        {"markers": boilerplate.MARKERS, "discovered_lines": rule["discovered"]}, indent=2), encoding="utf-8")

    # adjusted benchmark: same schema; only the hypothesis (and its derived cer) changes
    raw = [r for r in boilerplate.read_csv(ORIG["benchmark"])
           if r["condition"] == boilerplate.CONDITION and r["document_id"] in keep]
    by = {r["document_id"]: r for r in rows}
    adj = []
    for r in raw:
        r2 = dict(r)
        r2["hypothesis"] = boilerplate.adjusted_raw_hypothesis(r["document_id"], rule)
        r2["cer"] = by[r["document_id"]]["cer_adjusted"]
        adj.append(r2)
    write_csv(out / "adjusted_benchmark" / "per_document.csv", adj, list(raw[0]))
    if smoke:  # the real arm still uses the ORIGINAL transcripts; subset them for speed
        write_csv(out / "original_benchmark_subset" / "per_document.csv", raw, list(raw[0]))
    orig_c = [r["cer_original"] for r in rows if r["document_id"] in keep]
    adj_c = [r["cer_adjusted"] for r in rows if r["document_id"] in keep]
    log(f"target CER median {statistics.median(orig_c):.3f} -> {statistics.median(adj_c):.3f}; "
        f"documents with a changed target: {sum(by[d]['target_changed'] for d in keep)} of {len(keep)}")


def step_calibrate(out: Path, smoke: bool) -> None:
    cmd = [PY, S / "run_simulator_calibration.py", "--match-real",
           "--benchmark-dir", out / "adjusted_benchmark",
           "--metadata", ORIG["metadata"], "--error-structure", ORIG["error_structure"],
           "--output-dir", out / "calibration"]
    if smoke:
        cmd += ["--realizations", "2"]
    run(cmd, "calibrate four arms to the adjusted CER")


def step_corpora(out: Path, smoke: bool) -> None:
    bench_dir = out / "original_benchmark_subset" if smoke else ORIG["benchmark"].parent
    run([PY, S / "build_simulated_corpora.py", "--calibration-dir", out / "calibration",
         "--benchmark-dir", bench_dir, "--error-structure", ORIG["error_structure"],
         "--output-dir", out / "corpora"], "build simulated corpora (real arm = original TrOCR text)")


def step_propagate(out: Path, device: int) -> None:
    run([PY, S / "run_ocr_propagation.py", "--benchmark-dir", out / "corpora",
         "--output-dir", out / "propagation", "--extractors", "transformer",
         "--device", str(device)], f"entity extraction ({'cpu' if device < 0 else f'cuda:{device}'})")


def step_exchange(out: Path) -> None:
    run([PY, S / "analyze_exchangeability.py", "--propagation-dir", out / "propagation",
         "--calibration-dir", out / "calibration", "--error-structure", ORIG["error_structure"],
         "--output-dir", out / "exchangeability"], "gap on the new common document set")
    n = filter_propagation(out / "propagation" / "per_document.csv",
                           out / "propagation_orig47" / "per_document.csv", set(original_common47()))
    run([PY, S / "analyze_exchangeability.py", "--propagation-dir", out / "propagation_orig47",
         "--calibration-dir", out / "calibration", "--error-structure", ORIG["error_structure"],
         "--output-dir", out / "exchangeability_orig47"], f"gap on the paper's original 47 documents ({n} rows)")


def step_report(out: Path) -> dict:
    cer = {r["document_id"]: r for r in boilerplate.read_csv(out / "cer_adjustment.csv")}
    new = boilerplate.read_csv(out / "propagation" / "per_document.csv")
    old = {(r["condition"], r["document_id"], r["scope"]): r for r in boilerplate.read_csv(ORIG["propagation"])}
    cols = ("reference_entities", "hypothesis_entities", "retained")
    checks = {"real_rows": 0, "real_rows_identical": 0, "unchanged_target_rows": 0,
              "unchanged_target_rows_identical": 0}
    for r in new:
        o = old.get((r["condition"], r["document_id"], r["scope"]))
        if r["condition"] == "real_ocr":
            checks["real_rows"] += 1
            checks["real_rows_identical"] += bool(o and all(o[c] == r[c] for c in cols))
        elif cer[r["document_id"]]["target_changed"] == "False":
            checks["unchanged_target_rows"] += 1
            checks["unchanged_target_rows_identical"] += bool(o and all(o[c] == r[c] for c in cols))
    log(f"reproduction: real-OCR rows identical {checks['real_rows_identical']}/{checks['real_rows']}; "
        f"rows of documents with unchanged target identical "
        f"{checks['unchanged_target_rows_identical']}/{checks['unchanged_target_rows']}")

    cal = boilerplate.read_csv(out / "calibration" / "per_document.csv")
    conv_arm = {a: sum(1 for r in cal if r["generator"] == a and r["converged"] == "True") for a in ARMS}

    def pick(path: Path) -> dict:
        if not path.is_file():
            return {}
        return {r["generator"]: r for r in boilerplate.read_csv(path)
                if r["split"] == "all" and r["scope"] == "all" and r["metric"] == "retention"}

    orig, new_c, new47 = pick(ORIG["gaps"]), pick(out / "exchangeability" / "gaps.csv"), \
        pick(out / "exchangeability_orig47" / "gaps.csv")
    held = {k: {r["generator"]: r for r in boilerplate.read_csv(p)
                if r["split"] == "held_out" and r["scope"] == "all" and r["metric"] == "retention"}
            for k, p in (("original", ORIG["gaps"]), ("adjusted_new_common", out / "exchangeability" / "gaps.csv"),
                         ("adjusted_original_47", out / "exchangeability_orig47" / "gaps.csv")) if p.is_file()}
    table = []
    for a in ARMS:
        row = {"arm": a}
        for tag, src in (("original", orig), ("adjusted_new_common", new_c), ("adjusted_original_47", new47)):
            g = src.get(a)
            if g:
                row.update({f"{tag}_documents": int(g["documents"]), f"{tag}_real": float(g["real"]),
                            f"{tag}_simulated": float(g["simulated"]), f"{tag}_gap": float(g["gap"]),
                            f"{tag}_ci_low": float(g["ci_low"]), f"{tag}_ci_high": float(g["ci_high"]),
                            f"{tag}_excludes_zero": g["excludes_zero"]})
        table.append(row)
    write_csv(out / "gap_comparison.csv", table, sorted({k for r in table for k in r}, key=lambda k: (k != "arm", k)))

    cal_docs = {r["document_id"] for r in boilerplate.read_csv(out / "calibration" / "per_document.csv")}
    keep = [r for d, r in cer.items() if d in cal_docs]
    summary = {
        "documents": len(keep),
        "target_cer_median": {"original": statistics.median(float(r["cer_original"]) for r in keep),
                              "adjusted": statistics.median(float(r["cer_adjusted"]) for r in keep)},
        "documents_with_changed_target": sum(r["target_changed"] == "True" for r in keep),
        "converged_per_arm_adjusted": conv_arm,
        "reproduction_checks": checks,
        "gaps_pooled": table,
        "gaps_held_out": {k: {a: {c: v[a][c] for c in ("documents", "real", "simulated", "gap", "ci_low", "ci_high")}
                              for a in ARMS if a in v} for k, v in held.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def g(row, tag):
        if f"{tag}_gap" not in row:
            return "n/a"
        return (f"{100 * row[f'{tag}_gap']:+.1f} pp [{100 * row[f'{tag}_ci_low']:+.1f}, "
                f"{100 * row[f'{tag}_ci_high']:+.1f}] (n={row[f'{tag}_documents']}; "
                f"real {100 * row[f'{tag}_real']:.1f}%, sim {100 * row[f'{tag}_simulated']:.1f}%)")

    md = ["# Analysis 7: matching CER with off-page TrOCR text removed\n",
          "Output of `posthoc_analyses/analysis7_cer_robustness.py`. Gap = simulated - real strict "
          "retention, pooled split, paired contributor-clustered bootstrap 95% CI (10,000 resamples, seed 20260906).\n",
          f"- Target CER median: {summary['target_cer_median']['original']:.3f} (paper) -> "
          f"{summary['target_cer_median']['adjusted']:.3f} (off-page lines removed); "
          f"{summary['documents_with_changed_target']} of {len(keep)} documents change target.",
          "- Documents matched within tolerance per arm (adjusted): "
          + ", ".join(f"{a} {n}" for a, n in conv_arm.items()) + ".",
          f"- Reproduction: real-OCR rows identical to the paper's run {checks['real_rows_identical']}/{checks['real_rows']}; "
          f"rows for documents whose target did not change identical "
          f"{checks['unchanged_target_rows_identical']}/{checks['unchanged_target_rows']}.",
          "",
          "| arm | paper (original CER) | adjusted CER, new common set | adjusted CER, paper's 47 docs |",
          "|---|---|---|---|"]
    for row in table:
        md.append(f"| {row['arm']} | {g(row, 'original')} | {g(row, 'adjusted_new_common')} | {g(row, 'adjusted_original_47')} |")
    if checks["real_rows_identical"] != checks["real_rows"]:
        md += ["", "**WARNING: the extractor did not reproduce the paper's real-OCR entities on every row. "
               "Do not use these numbers until that is explained (GPU vs CPU arithmetic is the usual cause; "
               "re-run with --device cpu).**"]
    md += ["", "Not done: a reading-order-corrected CER. CER needs an alignment order, and TrOCR here is run "
           "line by line in a fixed top-to-bottom order, so there is no separate reading-order error to remove "
           "without a different matching statistic. The paper's reading-order remark concerns Tesseract on ClinOCR.", ""]
    (out / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    log("\n" + "\n".join(md))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help=f"tiny subset {SMOKE_DOCS}, 2 realizations")
    ap.add_argument("--device", type=int, default=-1)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true", help="re-run steps already marked done")
    args = ap.parse_args(argv)
    out = args.output_dir.resolve()
    guard_output(out)
    out.mkdir(parents=True, exist_ok=True)
    for k, p in ORIG.items():
        if not p.exists():
            raise FileNotFoundError(f"missing input {k}: {p}")
    wanted = [s for s in args.steps.split(",") if s]
    for s in wanted:
        if s not in STEPS:
            raise SystemExit(f"unknown step {s}; choose from {STEPS}")
    for s in STEPS:
        if s not in wanted:
            continue
        d = out / f"_{s}"
        if is_done(d) and not args.force and s != "report":
            log(f"skip {s} (already done; --force to redo)")
            continue
        log(f"=== analysis 7 step: {s} ===")
        if s == "selfcheck":
            step_selfcheck(out)
        elif s == "prepare":
            step_prepare(out, args.smoke)
        elif s == "calibrate":
            step_calibrate(out, args.smoke)
        elif s == "corpora":
            step_corpora(out, args.smoke)
        elif s == "propagate":
            step_propagate(out, args.device)
        elif s == "exchange":
            step_exchange(out)
        elif s == "report":
            step_report(out)
        mark_done(d, {"step": s, "smoke": args.smoke, "device": args.device})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
