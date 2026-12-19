"""W14 diagnostics D1-D5: why AMR x Tesseract vanishes, and whether two anomalies are bugs.

Rules, pre-registered before this ran: results/diagnostics/DIAGNOSTIC_RULES.md.
Read-only on results/; writes only results/diagnostics/. No OCR, calibration,
corpus generation or extraction: everything is recomputed from saved entity texts
and saved texts. The interval is the main analysis's own paired cluster bootstrap,
imported, with the main analysis's seeds.

Self-check before anything is written: the unstratified retention recomputed from
the entity texts must equal the saved `retained` column on every row, and the
unstratified pooled gaps must reproduce each setting's gaps.csv to 1e-12.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Levenshtein import editops

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from analyze_exchangeability import paired_clustered_bootstrap, parse_condition, seed_for  # noqa: E402
from src.pipeline.real_ocr import normalize_text  # noqa: E402
from src.provenance import git_state, sha256_file  # noqa: E402

csv.field_size_limit(2**31 - 1)
ARMS = ("uniform-naive", "uniform-fitted", "clustered-naive", "clustered-fitted")
B = 10000
MIN_DOCS = 10
OUT = ROOT / "results" / "diagnostics"
R = ROOT / "results"
REP = R / "replication"
PAIR_DOCS = REP / "amr_tesseract" / "engine_pair" / "documents.txt"
INPUTS: set[Path] = set()


def read(path: Path) -> list[dict[str, str]]:
    INPUTS.add(path)
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def ents(field: str) -> Counter:
    return Counter(field.split(" | ")) if field else Counter()


def alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


# --------------------------------------------------------------------------- #
# settings: entity multisets per document, common documents, cluster order
# --------------------------------------------------------------------------- #
class Setting:
    def __init__(self, name, prop, cal, gaps, restrict=None):
        self.name, self.gaps_csv = name, gaps
        self.cal = read(cal)
        unmatched = {(r["document_id"], r["generator"]) for r in self.cal
                     if r["target_kind"] == "matched" and r["converged"] != "True"}
        self.cer = {r["document_id"]: float(r["target_cer"]) for r in self.cal}
        self.real, self.group = {}, {}
        # insertion order matters: it fixes the cluster order, hence the bootstrap draws
        self.sim: dict[str, dict[str, list]] = {a: {} for a in ARMS}
        for row in read(prop / "per_document.csv"):
            if row["scope"] != "all":
                continue
            doc = row["document_id"]
            self.group[doc] = row["group"]
            ref, hyp = ents(row["reference_entity_texts"]), ents(row["hypothesis_entity_texts"])
            assert sum((ref & hyp).values()) == int(row["retained"]), (name, doc, row["condition"])
            assert sum(ref.values()) == int(row["reference_entities"]), (name, doc)
            if row["condition"] == "real_ocr":
                self.real[doc] = (ref, hyp)
                continue
            parsed = parse_condition(row["condition"])
            if parsed is None or (doc, parsed["generator"]) in unmatched:
                continue
            self.sim[parsed["generator"]].setdefault(doc, []).append((parsed["realization"], hyp))
        self.common = set(self.real).intersection(*(set(self.sim[a]) for a in ARMS))
        if restrict is not None:
            self.common &= restrict

    def docs(self, arm, subset=None):
        return [d for d in self.sim[arm] if d in self.common and d in self.real
                and (subset is None or d in subset)]

    def gap(self, arm, keep=None, subset=None, real_credit=None, ratio=False):
        """Pooled paired gap for one arm; `keep` filters entity strings,
        `real_credit` subtracts spurious credit from the real numerator."""
        docs = self.docs(arm, subset)
        if not docs:
            return None
        clusters_map = defaultdict(list)
        for d in docs:
            clusters_map[self.group[d]].append(d)
        clusters = [sorted(v) for v in clusters_map.values()]
        real_side, sim_side = {}, {}
        for d in docs:
            ref, hyp = self.real[d]
            num, den = retained(ref, hyp, keep)
            if real_credit:
                num -= real_credit.get(d, 0)
            real_side[d] = (num, den)
            draws = self.sim[arm][d]
            sim_side[d] = (sum(retained(ref, h, keep)[0] for _, h in draws) / len(draws), den)
        seed = seed_for(arm, -1.0, "all", "all", "retention")
        res = paired_clustered_bootstrap(clusters, real_side, sim_side, B, seed)
        res["documents"] = len(docs)
        if ratio and res["point"] is not None:
            res["ratio"] = ratio_bootstrap(clusters, real_side, sim_side, seed, res)
        return res


def retained(ref: Counter, hyp: Counter, keep=None) -> tuple[float, float]:
    items = [(s, c) for s, c in ref.items() if keep is None or keep(s)]
    return sum(min(c, hyp[s]) for s, c in items), sum(c for _, c in items)


def ratio_bootstrap(clusters, real, sim, seed, check) -> dict:
    """r = sim/real - 1 on the same draws as paired_clustered_bootstrap.
    Re-derives the gap interval from the same draws and asserts it matches."""
    rn = np.array([sum(real[d][0] for d in c) for c in clusters], float)
    rd = np.array([sum(real[d][1] for d in c) for c in clusters], float)
    sn = np.array([sum(sim[d][0] for d in c) for c in clusters], float)
    sd = np.array([sum(sim[d][1] for d in c) for c in clusters], float)
    rng = np.random.default_rng(seed)
    gaps, ratios = [], []
    for _ in range(B):
        pick = rng.integers(0, len(clusters), size=len(clusters))
        a, b = rd[pick].sum(), sd[pick].sum()
        if a <= 0 or b <= 0:
            continue
        real_rate, sim_rate = rn[pick].sum() / a, sn[pick].sum() / b
        gaps.append(sim_rate - real_rate)
        if real_rate > 0:
            ratios.append(sim_rate / real_rate - 1)
    low, high = np.percentile(gaps, [2.5, 97.5])
    assert abs(low - check["ci95"][0]) < 1e-12 and abs(high - check["ci95"][1]) < 1e-12
    point = (sn.sum() / sd.sum()) / (rn.sum() / rd.sum()) - 1
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"point": float(point), "ci95": [float(lo), float(hi)], "draws": len(ratios)}


def verdict(results: dict) -> str:
    if any(r is None or r["ci95"] is None for r in results.values()):
        return "INCOMPLETE"
    if all(r["ci95"][1] < 0 for r in results.values()):
        return "HOLDS"
    if all(r["ci95"][0] <= 0 <= r["ci95"][1] for r in results.values()):
        return "VANISHES"
    return "MIXED"


def label(results: dict) -> str:
    n = next(iter(results.values()))["documents"]
    return verdict(results) if n >= MIN_DOCS else f"uninformative (n={n})"


def all_arms(setting, **kw):
    return {a: setting.gap(a, **kw) for a in ARMS}


def self_check(setting: Setting) -> None:
    rows = {r["generator"]: r for r in read(setting.gaps_csv)
            if r["split"] == "all" and r["scope"] == "all" and r["metric"] == "retention"}
    for arm in ARMS:
        res, ref = setting.gap(arm), rows[arm]
        assert res["documents"] == int(ref["documents"]), (setting.name, arm)
        for mine, theirs in ((res["point"], ref["gap"]), (res["ci95"][0], ref["ci_low"]),
                             (res["ci95"][1], ref["ci_high"]), (res["real"], ref["real"])):
            assert abs(mine - float(theirs)) < 1e-12, (setting.name, arm, mine, theirs)
    print(f"self-check OK: {setting.name} reproduces {setting.gaps_csv.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #
def pct(x):
    return "" if x is None else f"{x * 100:.1f}%"


def gfmt(r, ci=True):
    if r is None or r["point"] is None:
        return "n/a"
    s = f"{r['point'] * 100:.1f}"
    return s + (f" ({r['ci95'][0] * 100:+.1f}, {r['ci95'][1] * 100:+.1f})" if ci and r["ci95"] else "")


def rfmt(r):
    q = r["ratio"]
    return f"{q['point'] * 100:.0f}% ({q['ci95'][0] * 100:+.0f}, {q['ci95'][1] * 100:+.0f})"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def write_csv(name, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def flat(setting, diag, key, arm, r):
    return {"diagnostic": diag, "setting": setting, "subset": key, "arm": arm,
            "documents": r["documents"] if r else 0, "clusters": r.get("clusters") if r else 0,
            "real": r.get("real") if r else None, "simulated": r.get("simulated") if r else None,
            "gap": r["point"] if r else None,
            "ci_low": r["ci95"][0] if r and r["ci95"] else None,
            "ci_high": r["ci95"][1] if r and r["ci95"] else None}


# --------------------------------------------------------------------------- #
# D1 entity length
# --------------------------------------------------------------------------- #
STRATA = {"1-3": lambda s: len(s) <= 3, "4-7": lambda s: 4 <= len(s) <= 7,
          "8+": lambda s: len(s) >= 8, ">=4": lambda s: len(s) >= 4}


def d1(settings, md, gap_rows, out):
    md.append("## D1 Entity length\n")
    for name, st in settings:
        docs = st.docs(ARMS[0])
        total = sum(sum(st.real[d][0].values()) for d in docs)
        rows, conc = [], {}
        diff = {a: {} for a in ARMS}
        for key, keep in STRATA.items():
            res = all_arms(st, keep=keep)
            share = sum(retained(st.real[d][0], st.real[d][0], keep)[1] for d in docs) / total
            for a in ARMS:
                gap_rows.append(flat(name, "D1", key, a, res[a]))
                if key != ">=4":
                    real_cnt = sum(retained(*st.real[d], keep)[0] for d in st.docs(a))
                    sim_cnt = sum(statistics.fmean(retained(st.real[d][0], h, keep)[0]
                                                   for _, h in st.sim[a][d]) for d in st.docs(a))
                    diff[a][key] = real_cnt - sim_cnt
            rows.append([key, pct(share), pct(res[ARMS[0]]["real"]),
                         " / ".join(pct(res[a]["simulated"]) for a in ARMS),
                         *(gfmt(res[a]) for a in ARMS), verdict(res)])
            out.setdefault(name, {})[key] = verdict(res)
        for a in ARMS:
            tot = sum(diff[a].values())
            conc[a] = diff[a]["1-3"] / tot if tot else None
        out[name]["share_of_real_advantage_in_1-3"] = conc
        md.append(f"### {name} ({len(docs)} documents, {total} reference mentions)\n")
        md.append(table(["stratum", "share of ref mentions", "real", "sim un / uf / cn / cf",
                         "un gap", "uf gap", "cn gap", "cf gap", "rule"], rows))
        md.append("\nShare of the real-minus-simulated retained-mention difference in 1-3: "
                  + ", ".join(f"{a} {v * 100:.0f}%" if v is not None else f"{a} n/a"
                              for a, v in conc.items()) + "\n")


# --------------------------------------------------------------------------- #
# D2 TrOCR boilerplate
# --------------------------------------------------------------------------- #
MARKERS = ("1961", "navigation menu", "download as pdf", "printable version")


def d2(trocr: Setting, md, gap_rows, out):
    md.append("## D2 TrOCR boilerplate\n")
    bench = {r["document_id"]: r for r in read(R / "real_ocr_benchmark" / "per_document.csv")
             if r["condition"] == "handwritten_clinical"}
    corpora = {r["document_id"]: r for r in read(REP / "second_extractor" / "corpora" / "per_document.csv")
               if r["condition"] == "real_ocr"}
    refs = {d: corpora[d]["reference"] for d in bench}
    lines = {}
    for d, row in bench.items():
        ls = [normalize_text(x) for x in row["hypothesis"].split("\n")]
        lines[d] = [x for x in ls if x]
        assert " ".join(lines[d]) == normalize_text(row["hypothesis"]) == corpora[d]["hypothesis"], d
    docs_with = Counter()
    for d, ls in lines.items():
        docs_with.update(set(ls))
    discovered = sorted(x for x, n in docs_with.items()
                        if n >= 3 and len(x) >= 4 and not any(x in ref for ref in refs.values()))
    marker_hit = lambda x: any(m in x for m in MARKERS)  # noqa: E731
    is_bp = lambda x: marker_hit(x) or x in set(discovered)  # noqa: E731
    line_rows = [{"line": x, "documents": docs_with[x],
                  "occurrences": sum(ls.count(x) for ls in lines.values()),
                  "rule": "+".join(k for k, ok in (("a", marker_hit(x)), ("b", x in discovered)) if ok)}
                 for x in sorted({x for ls in lines.values() for x in ls if is_bp(x)},
                                 key=lambda x: -docs_with[x])]
    write_csv("d2_boilerplate_lines.csv", line_rows)
    marker_in_refs = {m: sum(m in ref for ref in refs.values()) for m in MARKERS}

    per_doc, credit, credit_rows, also_in_bp = [], {}, [], [0]
    ins_bp_total = ins_total = bp_chars_total = 0
    for d in sorted(bench):
        hyp, ls = corpora[d]["hypothesis"], lines[d]
        spans, pos = [], 0
        for x in ls:
            if is_bp(x):
                spans.append((pos, pos + len(x)))
            pos += len(x) + 1
        inbp = np.zeros(len(hyp) + 1, bool)
        for a, b in spans:
            inbp[a:b] = True
        ops = editops(refs[d], hyp)
        ins = [dp for op, _, dp in ops if op == "insert"]
        ins_bp = sum(inbp[dp] for dp in ins)
        bp_chars = sum(b - a for a, b in spans)
        ins_bp_total += ins_bp
        ins_total += len(ins)
        bp_chars_total += bp_chars
        # spurious credit: retained strings found only inside boilerplate
        out_text = "|".join(alnum(" ".join(g)) for g in _blocks(ls, lambda x: not is_bp(x)))
        in_text = "|".join(alnum(" ".join(g)) for g in _blocks(ls, is_bp))
        ref_e, hyp_e = trocr.real[d] if d in trocr.real else (Counter(), Counter())
        c_doc = 0
        for s, c in (ref_e & hyp_e).items():
            n_out, n_in = out_text.count(s), in_text.count(s)
            if n_in and d in trocr.common:
                also_in_bp[0] += c
            cr = max(0, c - n_out) if n_in > 0 else 0
            if cr:
                credit_rows.append({"document_id": d, "string": s, "retained": c,
                                    "n_out": n_out, "n_in": n_in, "credit": cr})
            c_doc += cr
        credit[d] = c_doc
        per_doc.append({"document_id": d, "boilerplate_lines": len(spans), "boilerplate_chars": bp_chars,
                        "hypothesis_chars": len(hyp), "insertions": len(ins),
                        "insertions_in_boilerplate": int(ins_bp), "spurious_credit": c_doc,
                        "in_common_47": d in trocr.common})
    write_csv("d2_boilerplate_per_document.csv", per_doc)
    write_csv("d2_spurious_credit.csv", credit_rows or [{"document_id": "", "string": "", "retained": 0,
                                                          "n_out": 0, "n_in": 0, "credit": 0}])
    affected = [r for r in per_doc if r["boilerplate_lines"]]
    clean47 = {r["document_id"] for r in per_doc if not r["boilerplate_lines"] and r["in_common_47"]}
    sub = all_arms(trocr, subset=clean47)
    nocredit = all_arms(trocr, real_credit=credit)
    for a in ARMS:
        gap_rows.append(flat("AMR x TrOCR", "D2", "zero-boilerplate", a, sub[a]))
        gap_rows.append(flat("AMR x TrOCR", "D2", "no-spurious-credit", a, nocredit[a]))
    c47 = sum(credit[d] for d in trocr.common)
    r47 = sum(retained(*trocr.real[d])[0] for d in trocr.common)
    out.update({"documents_affected": len(affected), "documents_affected_in_common_47":
                sum(r["in_common_47"] for r in affected), "zero_boilerplate_common_47": len(clean47),
                "insertions_in_boilerplate_share": ins_bp_total / ins_total,
                "boilerplate_chars_over_insertions": bp_chars_total / ins_total,
                "spurious_credit_common_47": c47, "real_retained_common_47": r47,
                "posthoc_retained_also_inside_boilerplate_common_47": also_in_bp[0],
                "zero_boilerplate_rule": label(sub), "no_spurious_credit_rule": verdict(nocredit),
                "discovered_lines": discovered, "markers_in_references": marker_in_refs})
    md.append(table(["line (normalised)", "documents", "occurrences", "rule"],
                    [[r["line"][:70], r["documents"], r["occurrences"], r["rule"]] for r in line_rows]))
    md.append(f"\nMarker occurrences in the 62 normalised references: {marker_in_refs}\n")
    md.append(table(["quantity", "value"], [
        ["documents with >=1 boilerplate line (of 62)", len(affected)],
        ["... of which in common-47", out["documents_affected_in_common_47"]],
        ["insertions inside boilerplate spans / all insertions (aligned)",
         f"{ins_bp_total} / {ins_total} = {pct(ins_bp_total / ins_total)}"],
        ["boilerplate characters / all insertions (upper bound)", pct(bp_chars_total / ins_total)],
        ["zero-boilerplate documents in common-47", len(clean47)],
        ["spurious credit in common-47 (retained mentions)", f"{c47} of {r47}"],
        ["post hoc: retained mentions whose string also occurs inside boilerplate", also_in_bp[0]],
    ]))
    md.append("")
    md.append(table(["recomputation", "docs", "real", "un gap", "uf gap", "cn gap", "cf gap", "rule"], [
        ["zero-boilerplate subset", sub[ARMS[0]]["documents"], pct(sub[ARMS[0]]["real"]),
         *(gfmt(sub[a]) for a in ARMS), label(sub)],
        ["common-47 without spurious credit", nocredit[ARMS[0]]["documents"], pct(nocredit[ARMS[0]]["real"]),
         *(gfmt(nocredit[a]) for a in ARMS), verdict(nocredit)],
    ]))
    md.append("")


def _blocks(lines, pred):
    group = []
    for x in lines:
        if pred(x):
            group.append(x)
        elif group:
            yield group
            group = []
    if group:
        yield group


# --------------------------------------------------------------------------- #
# D3 engine split
# --------------------------------------------------------------------------- #
def d3(trocr, tess, pt, ps, md, gap_rows, out):
    md.append("## D3 Engine split\n")
    pair = sorted(pt.common)
    assert set(pair) == ps.common and len(pair) == 31
    per_doc = []
    for d in pair:
        row = {"document_id": d, "contributor": pt.group[d], "cer_trocr": pt.cer[d], "cer_tesseract": ps.cer[d]}
        for eng, st in (("trocr", pt), ("tesseract", ps)):
            ref, hyp = st.real[d]
            n, den = retained(ref, hyp)
            row[f"real_{eng}"] = n / den if den else None
            for a in ARMS:
                row[f"{a}_{eng}"] = (statistics.fmean(retained(ref, h)[0] for _, h in st.sim[a][d]) / den
                                     if den else None)
        per_doc.append(row)
    write_csv("d3_per_document.csv", per_doc)
    matched = {r["document_id"] for r in per_doc if abs(r["cer_trocr"] - r["cer_tesseract"]) <= 0.05}
    rows = []
    for eng, st in (("TrOCR", pt), ("Tesseract", ps)):
        res = all_arms(st, subset=matched)
        for a in ARMS:
            gap_rows.append(flat(f"engine pair {eng}", "D3", "|dCER|<=0.05", a, res[a]))
        rows.append([eng, "\\|ΔCER\\| ≤ 0.05", res[ARMS[0]]["documents"], pct(res[ARMS[0]]["real"]),
                     *(gfmt(res[a]) for a in ARMS), label(res)])
        out[f"matched_cer_{eng}"] = label(res)
    bins = {"<0.55": lambda c: c < 0.55, "0.55-0.70": lambda c: 0.55 <= c <= 0.70, ">0.70": lambda c: c > 0.70}
    for name, test in bins.items():
        for eng, st in (("TrOCR", pt), ("Tesseract", ps)):
            subset = {d for d in pair if test(st.cer[d])}
            res = all_arms(st, subset=subset) if subset else None
            if not res or res[ARMS[0]] is None:
                rows.append([eng, f"own CER {name}", 0, "", "", "", "", "", "empty"])
                continue
            n = res[ARMS[0]]["documents"]
            for a in ARMS:
                gap_rows.append(flat(f"engine pair {eng}", "D3", f"own CER {name}", a, res[a]))
            rows.append([eng, f"own CER {name}", n, pct(res[ARMS[0]]["real"]),
                         *(gfmt(res[a], ci=n >= MIN_DOCS) for a in ARMS), label(res)])
    t, s = out["matched_cer_TrOCR"], out["matched_cer_Tesseract"]
    out["split_at_matched_cer"] = ("uninformative" if "uninformative" in t + s else
                                   "persists" if (t, s) == ("HOLDS", "VANISHES") else
                                   "CER-driven" if t == s and t in ("HOLDS", "VANISHES") else "inconclusive")
    cer_t = [r["cer_trocr"] for r in per_doc]
    cer_s = [r["cer_tesseract"] for r in per_doc]
    md.append(f"31 paired documents. Median CER TrOCR {statistics.median(cer_t):.3f}, "
              f"Tesseract {statistics.median(cer_s):.3f}; Tesseract higher on "
              f"{sum(b > a for a, b in zip(cer_t, cer_s))} of 31; |ΔCER| ≤ 0.05 on {len(matched)}. "
              f"Per-document values: d3_per_document.csv.\n")
    md.append(table(["engine", "subset", "docs", "real", "un gap", "uf gap", "cn gap", "cf gap", "rule"], rows))
    md.append(f"\nSplit at matched CER (pre-registered reading): **{out['split_at_matched_cer']}**\n")

    # F3: TrOCR-sized gap vs Tesseract interval, absolute and relative
    f3_rows, excluded = [], {"absolute": [], "relative": []}
    for a in ARMS:
        t47, s41 = trocr.gap(a, ratio=True), tess.gap(a, ratio=True)
        abs_ex = s41["ci95"][0] > t47["point"]
        rel_ex = s41["ratio"]["ci95"][0] > t47["ratio"]["point"]
        excluded["absolute"].append(abs_ex)
        excluded["relative"].append(rel_ex)
        f3_rows.append([a, gfmt(t47, ci=False), f"{s41['ci95'][0] * 100:+.1f}", "yes" if abs_ex else "NO",
                        f"{t47['ratio']['point'] * 100:.0f}%", rfmt(s41), "yes" if rel_ex else "NO"])
    out["trocr_sized_gap_excluded"] = {k: v for k, v in excluded.items()}
    out["f3_condition"] = not (all(excluded["absolute"]) and all(excluded["relative"]))
    md.append("### F3 test: is a TrOCR-sized gap excluded on Tesseract (common-41)?\n")
    md.append(table(["arm", "TrOCR-47 gap pp", "Tess-41 CI low pp", "excluded (abs)",
                     "TrOCR-47 r = sim/real-1", "Tess-41 r (95% CI)", "excluded (rel)"], f3_rows))
    md.append(f"\nF3 condition (not excluded in >=1 arm on >=1 scale): **{out['f3_condition']}**\n")

    # why 41: unmatched cells
    cells = [r for r in tess.cal if r["target_kind"] == "matched"]
    unmatched = [r for r in cells if r["converged"] != "True"]
    write_csv("d3_tesseract_unmatched_cells.csv", [
        {k: r[k] for k in ("document_id", "generator", "target_cer", "search_cer",
                           "realized_cer_max", "gap")} for r in unmatched])
    by_doc = defaultdict(list)
    for r in unmatched:
        by_doc[r["document_id"]].append(r["generator"])
    ceiling = {a: max(float(r["realized_cer_max"]) for r in cells if r["generator"] == a) for a in ARMS}
    le80 = {d for d, c in tess.cer.items() if c <= 0.80}
    lost80 = sorted(d for d in le80 if d not in tess.common)
    out["tesseract_41"] = {"documents_cer_le_0.80": len(le80), "lost_among_le_0.80": lost80,
                           "max_achieved_cer_per_arm": ceiling}
    md.append("### Why 41 common documents on Tesseract\n")
    md.append(f"Documents with Tesseract CER ≤ 0.80: {len(le80)}; in common-41: {len(le80 & tess.common)}; "
              f"common documents above 0.80: {len(tess.common - le80)}.\n")
    md.append(table(["arm", "max realised CER (any cell)", "unmatched documents"],
                    [[a, f"{ceiling[a]:.3f}", sum(a in g for g in by_doc.values())] for a in ARMS]))
    md.append("")
    best = {(r["document_id"], r["generator"]): float(r["search_cer"]) for r in unmatched}
    md.append(table(["document", "Tesseract CER (target)", "unmatched in arms", "best clustered-fitted CER"],
                    [[d, f"{tess.cer[d]:.3f}", ", ".join(by_doc[d]),
                      f"{best[(d, 'clustered-fitted')]:.3f}" if (d, "clustered-fitted") in best else ""]
                     for d in lost80]))
    md.append("")


# --------------------------------------------------------------------------- #
# D4 second extractor
# --------------------------------------------------------------------------- #
def d4(x2: Setting, trocr: Setting, md, out):
    md.append("## D4 Second extractor (anomaly 7)\n")
    corpora = defaultdict(dict)
    for r in read(REP / "second_extractor" / "corpora" / "per_document.csv"):
        corpora[r["document_id"]][r["condition"]] = r["hypothesis"] if r["condition"] != "real_ocr" else r
    docs = sorted(x2.common & trocr.common)
    stats = {}
    for name, st in (("samrawal", x2), ("d4data", trocr)):
        refm = [s for d in docs for s in st.real[d][0].elements()]
        not_sub = sum(s not in alnum(corpora[d]["real_ocr"]["reference"])
                      for d in docs for s in st.real[d][0].elements())
        sim_counts = {a: [sum(h.values()) for d in docs for _, h in st.sim[a][d]] for a in ARMS}
        sim_not_sub = sim_total = 0
        for a in ARMS:
            for d in docs:
                for k, h in st.sim[a][d]:
                    text = alnum(corpora[d][f"{a}_matched_k{k:02d}"]) if f"{a}_matched_k{k:02d}" in corpora[d] else None
                    if text is None:
                        continue
                    sim_total += sum(h.values())
                    sim_not_sub += sum(c for s, c in h.items() if s not in text)
        real_zero = sum(sum(st.real[d][1].values()) == 0 for d in docs)
        res = all_arms(st, subset=set(docs))
        stats[name] = {
            "reference_mentions_per_doc": len(refm) / len(docs),
            "real_mentions_per_doc": statistics.fmean(sum(st.real[d][1].values()) for d in docs),
            "sim_mentions_per_doc": {a: statistics.fmean(v) for a, v in sim_counts.items()},
            "mean_reference_length": statistics.fmean(len(s) for s in refm),
            "median_reference_length": statistics.median(len(s) for s in refm),
            "share_ref_len_1_2": sum(len(s) <= 2 for s in refm) / len(refm),
            "share_ref_len_1_3": sum(len(s) <= 3 for s in refm) / len(refm),
            "share_ref_len_8plus": sum(len(s) >= 8 for s in refm) / len(refm),
            "share_ref_not_substring": not_sub / len(refm),
            "share_sim_mentions_not_substring": sim_not_sub / sim_total if sim_total else None,
            "share_sim_doc_realizations_zero": {a: sum(v == 0 for v in sim_counts[a]) / len(sim_counts[a])
                                                for a in ARMS},
            "real_docs_zero_mentions": real_zero,
            "real_retention": res[ARMS[0]]["real"],
            "sim_retention": {a: res[a]["simulated"] for a in ARMS},
        }
        ge4 = all_arms(st, subset=set(docs), keep=STRATA[">=4"])
        stats[name]["ge4"] = {a: [ge4[a]["real"], ge4[a]["simulated"]] for a in ARMS}
    s = stats["samrawal"]
    bug = [k for k, v in (("(i) reference not substrings > 5%", s["share_ref_not_substring"] > 0.05),
                          ("(ii) >=50% simulated realizations empty", any(
                              v >= 0.5 for v in s["share_sim_doc_realizations_zero"].values())
                           and s["real_docs_zero_mentions"] < len(docs)),
                          ("(iii) >20% reference mentions 1-2 chars", s["share_ref_len_1_2"] > 0.20)) if v]
    out.update({"documents": len(docs), "stats": stats, "bug_triggers": bug,
                "verdict": "PIPELINE BUG" if bug else "PLAUSIBLE"})
    rows = []
    for key, fmtf in (("reference_mentions_per_doc", "{:.1f}"), ("real_mentions_per_doc", "{:.1f}"),
                      ("mean_reference_length", "{:.1f}"), ("median_reference_length", "{:.1f}"),
                      ("share_ref_len_1_2", "pct"), ("share_ref_len_1_3", "pct"), ("share_ref_len_8plus", "pct"),
                      ("share_ref_not_substring", "pct"), ("share_sim_mentions_not_substring", "pct"),
                      ("real_docs_zero_mentions", "{}"), ("real_retention", "pct")):
        rows.append([key] + [pct(stats[n][key]) if fmtf == "pct" else fmtf.format(stats[n][key])
                             for n in ("samrawal", "d4data")])
    for key in ("sim_mentions_per_doc", "share_sim_doc_realizations_zero", "sim_retention"):
        f = (lambda v: f"{v:.1f}") if key == "sim_mentions_per_doc" else pct
        rows.append([key + " (un/uf/cn/cf)"] + [" / ".join(f(stats[n][key][a]) for a in ARMS)
                                                for n in ("samrawal", "d4data")])
    rows.append(["retention >=4 chars: real ; sim un/uf/cn/cf"] + [
        pct(stats[n]["ge4"][ARMS[0]][0]) + " ; " + " / ".join(pct(stats[n]["ge4"][a][1]) for a in ARMS)
        for n in ("samrawal", "d4data")])
    md.append(f"Common documents: {len(docs)}.\n")
    md.append(table(["quantity", "samrawal clinical-ner", "d4data"], rows))
    md.append(f"\nPre-registered verdict: **{out['verdict']}** (triggers: {bug or 'none'})\n")
    show = sorted(docs, key=lambda d: -sum(x2.real[d][0].values()))[:3]
    for d in show:
        ref, real = x2.real[d]
        k0, hyp0 = min(x2.sim["clustered-fitted"][d])
        md.append(f"**{d}** (samrawal). reference ({sum(ref.values())}): `{' | '.join(sorted(ref.elements()))[:900]}`\n")
        md.append(f"real OCR ({sum(real.values())}, retained {sum((ref & real).values())}): "
                  f"`{' | '.join(sorted(real.elements()))[:600]}`\n")
        md.append(f"clustered-fitted k{k0:02d} ({sum(hyp0.values())}, retained {sum((ref & hyp0).values())}): "
                  f"`{' | '.join(sorted(hyp0.elements()))[:600]}`\n")


# --------------------------------------------------------------------------- #
# D5 ClinOCR normal
# --------------------------------------------------------------------------- #
def classify(ref: str, hyp: str):
    c = Counter()
    damaged, inserts = [], []
    for op, sp, dp in editops(ref, hyp):
        if op == "insert":
            inserts.append(sp)
            c["whitespace-only" if hyp[dp] == " " else "inside-word"] += 1
        elif op == "delete":
            damaged.append(sp)
            c["whitespace-only" if ref[sp] == " " else "inside-word"] += 1
        else:
            damaged.append(sp)
            c["word-boundary" if (ref[sp] == " ") != (hyp[dp] == " ") else "inside-word"] += 1
    return c, damaged, inserts


def long_run_share(damaged):
    pos = sorted(set(damaged))
    if not pos:
        return 0, 0
    run, total_long = 1, 0
    for a, b in zip(pos, pos[1:] + [None]):
        if b is not None and b == a + 1:
            run += 1
            continue
        if run >= 10:
            total_long += run
        run = 1
    return total_long, len(pos)


def mention_spans(ref_norm: str, mentions: Counter):
    idx = [i for i, ch in enumerate(ref_norm) if ch in "abcdefghijklmnopqrstuvwxyz0123456789"]
    flat_ = "".join(ref_norm[i] for i in idx)
    spans, missing = [], 0
    for s, c in mentions.items():
        start = 0
        for _ in range(c):
            k = flat_.find(s, start)
            if k < 0:
                missing += 1
                continue
            spans.append((idx[k], idx[k + len(s) - 1] + 1))
            start = k + len(s)
    return spans, missing


def touched(spans, damaged, inserts, n):
    dmg = np.zeros(n + 1, int)
    dmg[list(set(damaged))] = 1
    dcum = np.concatenate([[0], np.cumsum(dmg)])
    ins = np.zeros(n + 1, int)
    for p in inserts:
        ins[p] += 1
    icum = np.concatenate([[0], np.cumsum(ins)])
    return sum(1 for a, b in spans if dcum[b] - dcum[a] > 0 or icum[b] - icum[a + 1] > 0)


def d5(clin: Setting, md, out):
    md.append("## D5 ClinOCR normal (anomaly 8)\n")
    corpora = defaultdict(dict)
    for r in read(REP / "clinocr_normal" / "corpora" / "per_document.csv"):
        corpora[r["document_id"]][r["condition"]] = r
    raw = {r["document_id"]: r for r in read(R / "image_conditions" / "per_document.csv")
           if r["condition"] == "clinocr_normal"}
    docs = sorted(clin.common)
    arms = {"real": None, **{a: a for a in ARMS}}
    agg = {k: {"cats": Counter(), "long": 0, "dmg": 0, "edits": 0, "chars": 0, "touched": 0.0, "located": 0}
           for k in arms}
    missing = 0
    raw_erased = raw_total = 0
    for d in docs:
        ref = corpora[d]["real_ocr"]["reference"]
        spans, miss = mention_spans(ref, clin.real[d][0])
        missing += miss
        variants = {"real": [corpora[d]["real_ocr"]["hypothesis"]]}
        for a in ARMS:
            variants[a] = [corpora[d][f"{a}_matched_k{k:02d}"]["hypothesis"] for k, _ in clin.sim[a][d]]
        for key, hyps in variants.items():
            g = agg[key]
            for h in hyps:
                cats, damaged, inserts = classify(ref, h)
                w = 1 / len(hyps)
                for cat, v in cats.items():
                    g["cats"][cat] += v * w
                lr, nd = long_run_share(damaged)
                g["long"] += lr * w
                g["dmg"] += nd * w
                g["edits"] += sum(cats.values()) * w
                g["touched"] += touched(spans, damaged, inserts, len(ref)) * w
            g["chars"] += len(ref)
            g["located"] += len(spans)
        rr, rh = raw[d]["reference"], raw[d]["hypothesis"]
        for op, sp, dp in editops(rr, rh):
            chars = [rr[sp]] if op == "delete" else [rh[dp]] if op == "insert" else [rr[sp], rh[dp]]
            raw_total += 1
            raw_erased += all(re.match(r"[^\w]", ch) for ch in chars)
    res = {}
    for key, g in agg.items():
        e = g["edits"]
        res[key] = {"cer_normalised": e / g["chars"],
                    **{f"share_{c}": g["cats"][c] / e for c in ("whitespace-only", "word-boundary", "inside-word")},
                    "share_damaged_in_runs_ge10": g["long"] / g["dmg"] if g["dmg"] else 0,
                    "touched_fraction": g["touched"] / g["located"]}
    real = res["real"]
    sim_cer = statistics.fmean(res[a]["cer_normalised"] for a in ARMS)
    metric_art = real["share_whitespace-only"] >= 0.5 and all(
        res[a]["share_whitespace-only"] < real["share_whitespace-only"] / 2 for a in ARMS)
    calib_art = abs(sim_cer / real["cer_normalised"] - 1) > 0.25
    genuine = all(res[a]["touched_fraction"] > real["touched_fraction"] for a in ARMS)
    v = ("ARTIFACT (metric)" if metric_art else "") + (" ARTIFACT (calibration)" if calib_art else "")
    v = v.strip() or ("GENUINE PLACEMENT EFFECT" if genuine else "MIXED")
    out.update({"documents": len(docs), "per_arm": res, "unlocated_mentions": missing,
                "located_mentions": agg["real"]["located"], "raw_edits_punct_or_newline_share": raw_erased / raw_total,
                "mean_sim_cer_over_real": sim_cer / real["cer_normalised"], "verdict": v})
    md.append(f"{len(docs)} documents; {agg['real']['located']} reference mentions located "
              f"({missing} not located). Raw-text edits that are punctuation/newline only "
              f"(erased by normalisation before CER, both arms): {pct(raw_erased / raw_total)}.\n")
    md.append(table(["arm", "normalised CER", "whitespace-only", "word-boundary", "inside-word",
                     "damaged pos. in runs >=10", "ref mentions touched"],
                    [[k, f"{r['cer_normalised']:.3f}", pct(r["share_whitespace-only"]), pct(r["share_word-boundary"]),
                      pct(r["share_inside-word"]), pct(r["share_damaged_in_runs_ge10"]), pct(r["touched_fraction"])]
                     for k, r in res.items()]))
    md.append(f"\nPre-registered verdict: **{v}**\n")
    # POST HOC, not pre-registered: is real damage moved text rather than destroyed text?
    # Word-bag recall ignores order, as the entity endpoint does; CER does not.
    recall = {}
    for key in ("real", *ARMS):
        hit = tot = 0.0
        for d in docs:
            ref_words = Counter(corpora[d]["real_ocr"]["reference"].split())
            hyps = ([corpora[d]["real_ocr"]["hypothesis"]] if key == "real" else
                    [corpora[d][f"{key}_matched_k{k:02d}"]["hypothesis"] for k, _ in clin.sim[key][d]])
            hit += statistics.fmean(sum((ref_words & Counter(h.split())).values()) for h in hyps)
            tot += sum(ref_words.values())
        recall[key] = hit / tot
    out["posthoc_word_bag_recall"] = recall
    md.append("Post hoc (not pre-registered), order-free word-bag recall of reference words: "
              + ", ".join(f"{k} {pct(v)}" for k, v in recall.items()) + "\n")
    show = sorted(docs, key=lambda d: -sum(clin.real[d][0].values()))[:3]
    for d in show:
        k0 = min(k for k, _ in clin.sim["clustered-fitted"][d])
        md.append(f"**{d}**\n\n```\nRAW REF : {raw[d]['reference'][:400]!r}\nRAW TESS: {raw[d]['hypothesis'][:400]!r}\n"
                  f"NORM REF: {corpora[d]['real_ocr']['reference'][:400]}\nNORM TES: {corpora[d]['real_ocr']['hypothesis'][:400]}\n"
                  f"SIM cf{k0:02d}: {corpora[d][f'clustered-fitted_matched_k{k0:02d}']['hypothesis'][:400]}\n```\n")


# --------------------------------------------------------------------------- #
def framing(d1o, d2o, d3o):
    t = d1o["AMR x TrOCR (common-47)"][">=4"]
    f2 = t == "VANISHES" or d2o["no_spurious_credit_rule"] == "VANISHES" or d2o["zero_boilerplate_rule"] == "VANISHES"
    if f2:
        return "F2"
    sub_ok = d2o["zero_boilerplate_rule"] in ("HOLDS",) or d2o["zero_boilerplate_rule"].startswith("uninformative")
    survives = t == "HOLDS" and d2o["no_spurious_credit_rule"] == "HOLDS" and sub_ok
    if not survives:
        return "MIXED"
    return "F3" if d3o["f3_condition"] else "F1"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    git = git_state(ROOT)
    pair = {x.strip() for x in PAIR_DOCS.read_text(encoding="utf-8").splitlines() if x.strip()}
    INPUTS.add(PAIR_DOCS)
    cal_t = R / "simulator_calibration_matched" / "per_document.csv"
    cal_s = REP / "amr_tesseract" / "calibration" / "per_document.csv"
    trocr = Setting("AMR x TrOCR (common-47)", R / "simulator_propagation_matched", cal_t,
                    R / "exchangeability_matched" / "gaps.csv")
    tess = Setting("AMR x Tesseract (common-41)", REP / "amr_tesseract" / "propagation", cal_s,
                   REP / "amr_tesseract" / "exchangeability" / "gaps.csv")
    pt = Setting("engine pair TrOCR (31)", R / "simulator_propagation_matched", cal_t,
                 REP / "amr_tesseract" / "engine_pair" / "trocr" / "gaps.csv", restrict=pair)
    ps = Setting("engine pair Tesseract (31)", REP / "amr_tesseract" / "propagation", cal_s,
                 REP / "amr_tesseract" / "engine_pair" / "tesseract" / "gaps.csv", restrict=pair)
    x2 = Setting("second extractor", REP / "second_extractor" / "propagation", cal_t,
                 REP / "second_extractor" / "exchangeability" / "gaps.csv")
    clin = Setting("ClinOCR normal", REP / "clinocr_normal" / "propagation",
                   REP / "clinocr_normal" / "calibration" / "per_document.csv",
                   REP / "clinocr_normal" / "exchangeability" / "gaps.csv")
    for st in (trocr, tess, pt, ps, x2, clin):
        self_check(st)

    md = ["# W14 diagnostics: generated tables\n",
          "Output of `scripts/diagnose_w14.py` under `DIAGNOSTIC_RULES.md`. Gaps: simulated - real "
          "strict retention, pp, paired cluster bootstrap 95% CI (10,000, main-analysis seeds). "
          "Arms: un uniform-naive, uf uniform-fitted, cn clustered-naive, cf clustered-fitted.\n"]
    gap_rows, o1, o2, o3, o4, o5 = [], {}, {}, {}, {}, {}
    d1([(trocr.name, trocr), (tess.name, tess), (pt.name, pt), (ps.name, ps)], md, gap_rows, o1)
    d2(trocr, md, gap_rows, o2)
    d3(trocr, tess, pt, ps, md, gap_rows, o3)
    d4(x2, trocr, md, o4)
    d5(clin, md, o5)
    frame = framing(o1, o2, o3)
    md.append(f"## Framing (mechanical, DIAGNOSTIC_RULES.md order)\n\n**{frame}**\n")
    write_csv("gaps.csv", gap_rows)
    (OUT / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(
        {"D1": o1, "D2": o2, "D3": o3, "D4": o4, "D5": o5, "framing": frame}, indent=2, default=str),
        encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({
        "git": git, "bootstrap": {"samples": B, "base_seed": 20260906, "seed": "seed_for(arm,-1.0,'all','all','retention')"},
        "code_sha256": sha256_file(Path(__file__)),
        "inputs": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(INPUTS)},
    }, indent=2), encoding="utf-8")
    print(f"framing: {frame}; wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
