"""Analysis 3 (post hoc): are the 15 excluded documents different from the 47 matched ones?

Read-only on results/. Writes only posthoc_analyses/output/analysis3/.
No OCR, no calibration, no extraction: everything comes from saved artifacts.

Inputs (all already in the repository):
  results/simulator_calibration_matched/per_document.csv  which arms converged per document
  results/real_ocr_benchmark/per_document.csv              real TrOCR CER, lengths, pages
  results/simulator_propagation_matched/per_document.csv   real-OCR strict retention, the
                                                           paper's matched-study text space
  results/ocr_propagation/per_document.csv                 real-OCR retention on raw text
  data/ocr_benchmarks/african_medical_records/metadata.csv contributor per document

Statistics (deliberately simple):
  * continuous covariates: medians/IQR per group, Mann-Whitney U (two-sided) and the
    rank-biserial effect size;
  * contributor: per-contributor counts and a permutation test (10,000 shuffles of the
    excluded label, fixed seed) of the chi-square statistic, because 15 contributors x
    2 groups is too sparse for an asymptotic test;
  * pooled real-OCR retention per group (ratio of sums, as in the paper) with a
    contributor-clustered bootstrap 95% CI of excluded minus matched (10,000 draws);
  * bounds: what the pooled 62-document gap would be if the simulators retained
    nothing on the excluded documents (most negative) or exactly as much as real OCR
    (gap 0 on them), using each arm's saved 47-document simulated retention.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import boilerplate  # noqa: E402

csv.field_size_limit(2**31 - 1)
ARMS = ("uniform-naive", "uniform-fitted", "clustered-naive", "clustered-fitted")
SEED = 20261216
B = 10000


def sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mwu(a, b):
    if not a or not b:
        return None, None
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    rbc = 2 * res.statistic / (len(a) * len(b)) - 1  # rank-biserial, + means a > b
    return float(res.pvalue), float(rbc)


def q(xs):
    xs = sorted(xs)
    if not xs:
        return ["", "", ""]
    a = np.percentile(xs, [25, 50, 75])
    return [float(a[1]), float(a[0]), float(a[2])]


def chi2_stat(table):
    t = np.asarray(table, float)
    exp = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nansum(np.where(exp > 0, (t - exp) ** 2 / exp, 0.0)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=HERE / "output" / "analysis3")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    R = ROOT / "results"
    inputs = {
        "calibration": R / "simulator_calibration_matched" / "per_document.csv",
        "benchmark": R / "real_ocr_benchmark" / "per_document.csv",
        "propagation_matched": R / "simulator_propagation_matched" / "per_document.csv",
        "propagation_raw": R / "ocr_propagation" / "per_document.csv",
        "gaps": R / "exchangeability_matched" / "gaps.csv",
        "metadata": ROOT / "data" / "ocr_benchmarks" / "african_medical_records" / "metadata.csv",
    }
    for k, p in inputs.items():
        if not p.exists():
            print(f"missing input {k}: {p}", file=sys.stderr)
            return 1

    cal = boilerplate.read_csv(inputs["calibration"])
    conv = defaultdict(dict)
    for r in cal:
        if r["target_kind"] == "matched":
            conv[r["document_id"]][r["generator"]] = r["converged"] == "True"
    bench = boilerplate.load_benchmark(inputs["benchmark"])
    contributor = {r["pair_id"]: r["contributor"] for r in boilerplate.read_csv(inputs["metadata"])}
    matched = sorted(d for d in bench if all(conv[d].get(a, False) for a in ARMS))
    excluded = sorted(d for d in bench if d not in matched)
    assert len(bench) == 62, len(bench)

    # real-OCR retention in the matched-study text space (normalised, transformer, scope all)
    real_m = {}
    for r in boilerplate.read_csv(inputs["propagation_matched"]):
        if r["condition"] == "real_ocr" and r["scope"] == "all":
            real_m[r["document_id"]] = (int(r["retained"]), int(r["reference_entities"]))
    real_raw = {}
    for r in boilerplate.read_csv(inputs["propagation_raw"]):
        if r["condition"] == boilerplate.CONDITION and r["scope"] == "all" and r["extractor"] == "transformer":
            real_raw[r["document_id"]] = (int(r["retained"]), int(r["reference_entities"]))

    rule = boilerplate.detect(bench)
    bp = {r["document_id"]: r for r in boilerplate.per_document(bench, rule)}

    rows = []
    for d in sorted(bench):
        b = bench[d]
        rm, rr = real_m.get(d), real_raw.get(d)
        rows.append({
            "document_id": d,
            "group": "matched_47" if d in matched else "excluded_15",
            "contributor": contributor.get(d, ""),
            "real_cer": float(b["cer"]),
            "real_wer": float(b["wer"]),
            "pages": int(b["page_count"]),
            "lines": int(b["line_count"]),
            "reference_characters": int(b["reference_characters"]),
            "reference_words": int(b["reference_words"]),
            "hypothesis_characters": int(b["hypothesis_characters"]),
            "boilerplate_chars": bp[d]["boilerplate_chars"],
            "reference_entities": rm[1] if rm else "",
            "real_retained": rm[0] if rm else "",
            "real_retention": (rm[0] / rm[1]) if rm and rm[1] else "",
            "real_retention_raw_text": (rr[0] / rr[1]) if rr and rr[1] else "",
            **{f"converged_{a}": conv[d].get(a, False) for a in ARMS},
            "arms_converged": sum(conv[d].get(a, False) for a in ARMS),
        })
    with open(out / "per_document.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # covariate comparison table
    covs = ["real_cer", "real_wer", "reference_characters", "reference_words", "pages", "lines",
            "hypothesis_characters", "boilerplate_chars", "reference_entities", "real_retention",
            "real_retention_raw_text"]
    table = []
    for c in covs:
        a = [r[c] for r in rows if r["group"] == "excluded_15" and r[c] != ""]
        b = [r[c] for r in rows if r["group"] == "matched_47" and r[c] != ""]
        p, rbc = mwu(a, b)
        qa, qb = q(a), q(b)
        table.append({"covariate": c, "n_excluded": len(a), "n_matched": len(b),
                      "excluded_median": qa[0], "excluded_q1": qa[1], "excluded_q3": qa[2],
                      "matched_median": qb[0], "matched_q1": qb[1], "matched_q3": qb[2],
                      "mann_whitney_p": p, "rank_biserial_excluded_vs_matched": rbc})
    with open(out / "comparison_table.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    # contributor
    names = sorted({r["contributor"] for r in rows})
    ct = {n: [sum(1 for r in rows if r["contributor"] == n and r["group"] == g)
              for g in ("excluded_15", "matched_47")] for n in names}
    obs = chi2_stat(list(ct.values()))
    rng = np.random.default_rng(SEED)
    labels = np.array([r["group"] == "excluded_15" for r in rows])
    contrib = np.array([names.index(r["contributor"]) for r in rows])
    ge = 0
    for _ in range(B):
        perm = rng.permutation(labels)
        t = np.zeros((len(names), 2))
        np.add.at(t, (contrib, np.where(perm, 0, 1)), 1)
        ge += chi2_stat(t) >= obs - 1e-12
    p_contrib = (ge + 1) / (B + 1)
    contrib_rows = [{"contributor": n, "excluded": ct[n][0], "matched": ct[n][1],
                     "documents": sum(ct[n])} for n in names]
    with open(out / "contributor_table.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(contrib_rows[0]))
        w.writeheader()
        w.writerows(contrib_rows)

    # pooled real retention per group + clustered bootstrap of the difference
    def pooled(docs, src):
        n = sum(src[d][0] for d in docs if d in src)
        den = sum(src[d][1] for d in docs if d in src)
        return n / den if den else None

    clusters = defaultdict(list)
    for d in bench:
        clusters[contributor[d]].append(d)
    cl = [sorted(v) for _, v in sorted(clusters.items())]
    rng = np.random.default_rng(SEED + 1)
    diffs = []
    for _ in range(B):
        pick = rng.integers(0, len(cl), len(cl))
        docs = [d for i in pick for d in cl[i]]
        e = [d for d in docs if d in excluded]
        m = [d for d in docs if d in matched]
        ne, de = sum(real_m[d][0] for d in e), sum(real_m[d][1] for d in e)
        nm, dm = sum(real_m[d][0] for d in m), sum(real_m[d][1] for d in m)
        if de and dm:
            diffs.append(ne / de - nm / dm)
    lo, hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))

    # bounds on a 62-document pooled gap (point estimates; arms' saved simulated retention)
    gaps = [g for g in boilerplate.read_csv(inputs["gaps"])
            if g["split"] == "all" and g["scope"] == "all" and g["metric"] == "retention"]
    den_m = sum(real_m[d][1] for d in matched)
    den_e = sum(real_m[d][1] for d in excluded)
    num_rm = sum(real_m[d][0] for d in matched)
    num_re = sum(real_m[d][0] for d in excluded)
    real62 = (num_rm + num_re) / (den_m + den_e)
    bounds = []
    for g in gaps:
        sim47 = float(g["simulated"])
        sim_num47 = sim47 * den_m
        lowest = (sim_num47 + 0) / (den_m + den_e) - real62
        equal = (sim_num47 + num_re) / (den_m + den_e) - real62
        bounds.append({"arm": g["generator"], "gap_47_published": float(g["gap"]),
                       "gap_62_if_sim_retains_0_on_excluded": lowest,
                       "gap_62_if_sim_equals_real_on_excluded": equal})

    summary = {
        "documents": {"total": len(bench), "matched": len(matched), "excluded": len(excluded)},
        "excluded_documents": excluded,
        "excluded_by_arms_converged": dict(Counter(r["arms_converged"] for r in rows if r["group"] == "excluded_15")),
        "pooled_real_retention": {"matched_47": pooled(matched, real_m), "excluded_15": pooled(excluded, real_m),
                                  "all_62": real62,
                                  "excluded_minus_matched_ci95_contributor_bootstrap": [lo, hi],
                                  "raw_text_matched_47": pooled(matched, real_raw),
                                  "raw_text_excluded_15": pooled(excluded, real_raw)},
        "contributor_test": {"chi2": obs, "permutation_p": p_contrib, "permutations": B,
                             "contributors_with_any_excluded": sum(1 for n in names if ct[n][0]),
                             "contributors": len(names)},
        "gap_bounds_62_documents": bounds,
        "seeds": {"permutation": SEED, "bootstrap": SEED + 1},
        "inputs_sha256": {k: sha(p) for k, p in inputs.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # short markdown summary
    def f(x, pct=False):
        if x == "" or x is None:
            return "n/a"
        return f"{100 * x:.1f}%" if pct else (f"{x:.3f}" if isinstance(x, float) else str(x))

    md = ["# Analysis 3: excluded (15) vs matched (47) documents\n",
          "Output of `posthoc_analyses/analysis3_selection_bias.py` from saved artifacts only.\n",
          "| covariate | excluded median [IQR] | matched median [IQR] | Mann-Whitney p | rank-biserial |",
          "|---|---|---|---|---|"]
    for t in table:
        pc = t["covariate"].startswith("real_retention")
        md.append(f"| {t['covariate']} | {f(t['excluded_median'], pc)} [{f(t['excluded_q1'], pc)}, {f(t['excluded_q3'], pc)}] "
                  f"| {f(t['matched_median'], pc)} [{f(t['matched_q1'], pc)}, {f(t['matched_q3'], pc)}] "
                  f"| {f(t['mann_whitney_p'])} | {f(t['rank_biserial_excluded_vs_matched'])} |")
    pr = summary["pooled_real_retention"]
    md += ["",
           f"Pooled real-OCR strict retention (matched-study text space): excluded {f(pr['excluded_15'], True)}, "
           f"matched {f(pr['matched_47'], True)}, all 62 {f(pr['all_62'], True)}; excluded minus matched "
           f"95% CI (contributor bootstrap, {B} draws) [{100 * lo:.1f}, {100 * hi:.1f}] pp.",
           "",
           f"Contributors: {summary['contributor_test']['contributors_with_any_excluded']} of {len(names)} have at least "
           f"one excluded document; permutation chi-square p = {p_contrib:.3f} ({B} permutations).",
           "",
           "Bounds on the pooled gap if all 62 documents could be compared (point estimates):",
           "",
           "| arm | published gap (47) | 62 docs, simulator retains 0 on excluded | 62 docs, simulator = real on excluded |",
           "|---|---|---|---|"]
    for b in bounds:
        md.append(f"| {b['arm']} | {100 * b['gap_47_published']:+.1f} pp | {100 * b['gap_62_if_sim_retains_0_on_excluded']:+.1f} pp "
                  f"| {100 * b['gap_62_if_sim_equals_real_on_excluded']:+.1f} pp |")
    md += ["", "Excluded documents: " + ", ".join(excluded), ""]
    (out / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
