"""Post hoc: does the real-vs-simulated gap change with error rate?

Read-only on results/. Uses the paper's saved matched-study artifacts only:
  results/simulator_propagation_matched/per_document.csv
  results/simulator_calibration_matched/per_document.csv
Restricted to the paper's 47 common documents. Documents are split into CER
tertiles (by the real TrOCR CER they were matched to); within each tertile the
pooled gap (simulated - real strict retention) is computed with the paper's
paired contributor-clustered bootstrap (imported from scripts/analyze_exchangeability.py,
10,000 resamples, seeds from its seed_for). Also reports the Spearman correlation of
the per-document gap with CER.

This is NOT a crossover test at controlled error rates (that needs new OCR at
lower CER); it only describes how the gap varies across the error rates present
in the 47 documents. Label it post hoc if used.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_exchangeability import paired_clustered_bootstrap, parse_condition, seed_for  # noqa: E402

csv.field_size_limit(2**31 - 1)
ARMS = ("uniform-naive", "uniform-fitted", "clustered-naive", "clustered-fitted")
OUT = Path(__file__).resolve().parent / "output" / "operating_point"


def rows(p):
    with open(p, encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def main() -> int:
    R = ROOT / "results"
    cal = rows(R / "simulator_calibration_matched" / "per_document.csv")
    conv = defaultdict(dict)
    for r in cal:
        conv[r["document_id"]][r["generator"]] = r["converged"] == "True"
    common = sorted(d for d, v in conv.items() if all(v.get(a) for a in ARMS))
    real, sim, group, cer = {}, defaultdict(lambda: defaultdict(list)), {}, {}
    for r in rows(R / "simulator_propagation_matched" / "per_document.csv"):
        if r["scope"] != "all" or r["document_id"] not in common:
            continue
        d = r["document_id"]
        group[d] = r["group"]
        num, den = float(r["retained"]), float(r["reference_entities"])
        if r["condition"] == "real_ocr":
            real[d] = (num, den)
            cer[d] = float(r["cer"])
            continue
        pc = parse_condition(r["condition"])
        if pc:
            sim[pc["generator"]][d].append(num)
    assert len(real) == 47, len(real)
    order = sorted(common, key=lambda d: cer[d])
    k = len(order)
    bins = {"low": order[: k // 3], "mid": order[k // 3: 2 * k // 3], "high": order[2 * k // 3:]}
    out_rows, per_doc = [], []
    for a in ARMS:
        simside = {d: (float(np.mean(sim[a][d])), real[d][1]) for d in common}
        for name, docs in bins.items():
            cl = defaultdict(list)
            for d in docs:
                cl[group[d]].append(d)
            res = paired_clustered_bootstrap([sorted(v) for v in cl.values()], real, simside, 10000,
                                             seed_for(a, -1.0, "all", f"cer_{name}", "retention"))
            out_rows.append({"arm": a, "cer_band": name, "documents": len(docs), "clusters": res["clusters"],
                             "cer_min": min(cer[d] for d in docs), "cer_max": max(cer[d] for d in docs),
                             "real": res["real"], "simulated": res["simulated"], "gap": res["point"],
                             "ci_low": res["ci95"][0], "ci_high": res["ci95"][1],
                             "excludes_zero": res["excludes_zero"]})
        gaps = [(simside[d][0] - real[d][0]) / real[d][1] if real[d][1] else np.nan for d in order]
        ok = [(cer[d], g) for d, g in zip(order, gaps) if not np.isnan(g)]
        rho, p = stats.spearmanr([c for c, _ in ok], [g for _, g in ok])
        per_doc.append({"arm": a, "spearman_rho_gap_vs_cer": float(rho), "p": float(p), "documents": len(ok)})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gap_by_cer_band.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    (OUT / "summary.json").write_text(json.dumps({"bands": out_rows, "correlation": per_doc}, indent=2), encoding="utf-8")
    md = ["# POST HOC: gap by CER band (paper's 47 documents)\n",
          "Gap = simulated - real strict retention, pp, paired contributor-clustered bootstrap 95% CI (10,000).\n",
          "| arm | band | CER range | docs | real | sim | gap [95% CI] |", "|---|---|---|---|---|---|---|"]
    for r in out_rows:
        md.append(f"| {r['arm']} | {r['cer_band']} | {r['cer_min']:.2f}-{r['cer_max']:.2f} | {r['documents']} | "
                  f"{100*r['real']:.1f}% | {100*r['simulated']:.1f}% | {100*r['gap']:+.1f} [{100*r['ci_low']:+.1f}, {100*r['ci_high']:+.1f}] |")
    md += ["", "| arm | Spearman rho (per-document gap vs CER) | p |", "|---|---|---|"]
    md += [f"| {c['arm']} | {c['spearman_rho_gap_vs_cer']:+.2f} | {c['p']:.3f} |" for c in per_doc]
    (OUT / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
