"""Score real OCR vs the four simulators against a small gold subset
(model-assisted labels, verified by one author).

The annotation files are not distributed. Expected location: documents/<ID>_annotations.csv (rows with
keep = yes count; mention_text must be the mention as written in the reference).
Uses saved texts and saved extractor outputs only; no model is run.

Two endpoints per gold mention m (both after the project's normalize_text):
  surface  : m survives verbatim in the hypothesis text (extractor-free)
  extractor: the extractor's output on the hypothesis contains m
             (lowercase alnum-only match, the paper's entity normalisation)
Gap = simulated - real, pooled over the annotated documents; simulated is the
mean over the 20 realizations. With ~10 documents report it descriptively
(a contributor bootstrap is printed but has very few clusters).
"""
from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parent
ROOT = KIT.parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_exchangeability import paired_clustered_bootstrap, parse_condition  # noqa: E402
from src.pipeline.real_ocr import normalize_text  # noqa: E402

csv.field_size_limit(2**31 - 1)
ARMS = ("uniform-naive", "uniform-fitted", "clustered-naive", "clustered-fitted")


def alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def main() -> int:
    gold = {}
    for f in sorted((KIT / "documents").glob("*_annotations.csv")):
        d = f.name.split("_annotations")[0]
        with open(f, encoding="utf-8", newline="") as h:
            ms = [r["mention_text"].strip() for r in csv.DictReader(h)
                  if r["mention_text"].strip() and r["keep(yes/no)"].strip().lower() == "yes"]
        if ms:
            gold[d] = ms
    if not gold:
        print("No annotated mentions yet (set keep = yes on the rows to count).")
        return 1
    R = ROOT / "results"
    texts, ents, group = defaultdict(dict), defaultdict(dict), {}
    with open(R / "simulated_corpora_matched" / "per_document.csv", encoding="utf-8", newline="") as h:
        for r in csv.DictReader(h):
            if r["document_id"] in gold:
                texts[r["document_id"]][r["condition"]] = r["hypothesis"]
    with open(R / "simulator_propagation_matched" / "per_document.csv", encoding="utf-8", newline="") as h:
        for r in csv.DictReader(h):
            if r["document_id"] in gold and r["scope"] == "all":
                group[r["document_id"]] = r["group"]
                ents[r["document_id"]][r["condition"]] = set(r["hypothesis_entity_texts"].split(" | ")) - {""}

    def score(d, cond):
        hyp = texts[d][cond]
        e = ents[d][cond]
        ms = gold[d]
        surf = sum(normalize_text(m) in hyp for m in ms)
        ext = sum(alnum(m) in e for m in ms)
        return surf, ext, len(ms)

    rows = []
    for d in sorted(gold):
        rs, re_, n = score(d, "real_ocr")
        per = defaultdict(list)
        for cond in texts[d]:
            pc = parse_condition(cond)
            if pc:
                per[pc["generator"]].append(score(d, cond))
        rows.append((d, n, rs, re_, {a: (np.mean([x[0] for x in per[a]]), np.mean([x[1] for x in per[a]])) for a in ARMS}))
    N = sum(r[1] for r in rows)
    print(f"{len(rows)} documents, {N} gold mentions")
    for k, name in ((0, "surface"), (1, "extractor")):
        real = sum((r[2] if k == 0 else r[3]) for r in rows) / N
        print(f"\n{name} retention: real {100*real:.1f}%")
        for a in ARMS:
            sim = sum(r[4][a][k] for r in rows) / N
            cl = defaultdict(list)
            for r in rows:
                cl[group[r[0]]].append(r[0])
            res = paired_clustered_bootstrap([sorted(v) for v in cl.values()],
                                             {r[0]: ((r[2] if k == 0 else r[3]), r[1]) for r in rows},
                                             {r[0]: (r[4][a][k], r[1]) for r in rows}, 10000, 20261217 + k)
            print(f"  {a:17s} sim {100*sim:5.1f}%  gap {100*(sim-real):+5.1f} pp  "
                  f"[{100*res['ci95'][0]:+.1f}, {100*res['ci95'][1]:+.1f}] ({res['clusters']} contributors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
