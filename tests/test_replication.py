"""W14 replication batch: template grouping, document restriction, and the decision rule.

The load-bearing test is `test_template_grouping_clusters_by_template_not_by_document`.
Without `--group-by template` a ClinOCR run silently falls back to one cluster per
document and loses its train / held-out split entirely -- which is what happened to the
committed image-condition intervals. That is pinned here on synthetic data, alongside
the independent verifier agreeing with the producer under the same flags.
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_error_structure  # noqa: E402
import analyze_exchangeability  # noqa: E402
import replication_tools  # noqa: E402
import verify_exchangeability  # noqa: E402
from analyze_error_structure import read_split_file, read_templates  # noqa: E402
from run_ocr_propagation import load_group_map  # noqa: E402

ARMS = replication_tools.ARMS


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_parquet(path, doc_ids, subset="normal"):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "doc_id": doc_ids,
        "subset": [subset] * len(doc_ids),
        "template": [int(d.split("_t")[1].split("_")[0]) for d in doc_ids],
    }).to_parquet(path)


# --------------------------------------------------------------------------- #
# template map and split
# --------------------------------------------------------------------------- #
def test_read_templates_maps_both_id_forms(tmp_path):
    parquet = tmp_path / "clinocr.parquet"
    write_parquet(parquet, ["normal_t1_s2", "normal_t3_s4"])
    templates = read_templates(parquet)
    assert templates["normal_t1_s2"] == templates["t1_s2"] == "1"
    assert templates["t3_s4"] == "3"


def test_real_clinocr_parquet_maps_every_image_condition_document():
    parquet = analyze_error_structure.CLINOCR_PARQUET
    benchmark = ROOT / "results" / "image_conditions" / "per_document.csv"
    if not parquet.is_file() or not benchmark.is_file():
        pytest.skip("ClinOCR data not present (data/ is gitignored)")
    templates = read_templates(parquet)
    ids = {r["document_id"] for r in replication_tools.read_csv(benchmark)}
    assert len(ids) == 56 and ids <= set(templates)
    assert all(templates[d] == d.split("_")[0][1:] for d in ids)


def test_load_group_map_maps_pair_keys_only_when_asked(tmp_path):
    parquet = tmp_path / "clinocr.parquet"
    write_parquet(parquet, ["normal_t1_s2"])
    default = load_group_map(tmp_path / "no_amr", parquet)
    assert default == {"normal_t1_s2": ("template", "1")}
    paired = load_group_map(tmp_path / "no_amr", parquet, pair_keys=True)
    assert paired["t1_s2"] == ("template", "1")
    assert paired["normal_t1_s2"] == ("template", "1")


def test_split_file_is_respected_and_unknown_groups_are_rejected(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["1", "2"], "held_out": ["3"]}), encoding="utf-8")
    assert read_split_file(split, ["1", "3"]) == {"1": "train", "3": "held_out"}
    with pytest.raises(ValueError, match="9"):
        read_split_file(split, ["1", "9"])


def test_template_split_file_matches_the_seeded_rule():
    committed = json.loads(
        (ROOT / "results" / "replication" / "clinocr_template_split.json").read_text(encoding="utf-8")
    )
    rule = replication_tools.template_split(range(1, 9), seed=20260906, held_out=3)
    assert committed["train"] == rule["train"] == ["1", "2", "5", "7", "8"]
    assert committed["held_out"] == rule["held_out"] == ["3", "4", "6"]


# --------------------------------------------------------------------------- #
# error structure: template mode, and the default left untouched
# --------------------------------------------------------------------------- #
def _benchmark(tmp_path, ids, condition="cond"):
    rows = [{"condition": condition, "document_id": d,
             "reference": "patient was given paracetamol for fever",
             "hypothesis": "patlent was givn paracetam0l fr fever"} for d in ids]
    write_csv(tmp_path / "bench" / "per_document.csv", rows)
    return tmp_path / "bench"


def _run(module, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", [module.__file__, *map(str, argv)])
    return module.main()


@pytest.mark.skipif(not (ROOT / "data" / "ocr_benchmarks" / "african_medical_records" / "metadata.csv").is_file(),
                    reason="dataset-derived input is not distributed")
def test_error_structure_template_mode_uses_the_split_file(tmp_path, monkeypatch):
    ids = ["t1_s2", "t1_s3", "t2_s2", "t3_s2"]
    bench = _benchmark(tmp_path, ids)
    parquet = tmp_path / "clinocr.parquet"
    write_parquet(parquet, [f"poor_{d}" for d in ids], subset="poor")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["1", "2"], "held_out": ["3"]}), encoding="utf-8")
    out = tmp_path / "es"
    assert _run(analyze_error_structure, monkeypatch, [
        "--benchmark-dir", bench, "--condition", "cond", "--output-dir", out,
        "--group-by", "template", "--clinocr-parquet", parquet, "--split-file", split,
    ]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["group_by"] == "template"
    assert summary["contributor_split"]["train"] == ["1", "2"]
    assert summary["contributor_split"]["held_out"] == ["3"]
    assert summary["train"]["documents"] == 3 and summary["held_out"]["documents"] == 1


def test_error_structure_template_mode_without_split_file_refuses(tmp_path, monkeypatch):
    bench = _benchmark(tmp_path, ["t1_s2"])
    parquet = tmp_path / "clinocr.parquet"
    write_parquet(parquet, ["poor_t1_s2"], subset="poor")
    assert _run(analyze_error_structure, monkeypatch, [
        "--benchmark-dir", bench, "--condition", "cond", "--output-dir", tmp_path / "es",
        "--group-by", "template", "--clinocr-parquet", parquet,
    ]) == 1


def test_error_structure_default_mode_writes_no_group_key(tmp_path, monkeypatch):
    ids = ["AMR_A", "AMR_B", "AMR_C"]
    bench = _benchmark(tmp_path, ids, condition="handwritten_clinical")
    metadata = tmp_path / "metadata.csv"
    write_csv(metadata, [{"pair_id": d, "contributor": f"writer{i}"} for i, d in enumerate(ids)])
    out = tmp_path / "es"
    assert _run(analyze_error_structure, monkeypatch, [
        "--benchmark-dir", bench, "--metadata", metadata, "--output-dir", out,
    ]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert "group_by" not in summary
    assert summary["split_rule"].startswith("contributors ordered by")


# --------------------------------------------------------------------------- #
# exchangeability and its verifier under template grouping
# --------------------------------------------------------------------------- #
TEMPLATES = {"1": "train", "2": "train", "3": "held_out", "4": "held_out"}


def _exchangeability_inputs(tmp_path):
    """4 templates x 3 documents, two arms, two realizations; simulated < real."""
    documents = [f"t{t}_s{s}" for t in TEMPLATES for s in (2, 3, 4)]
    rows = []
    for index, document in enumerate(documents):
        template = document.split("_")[0][1:]
        base = {"document_id": document, "group_type": "template", "group": template,
                "extractor": "transformer", "scope": "all", "reference_entities": 10}
        rows.append({**base, "condition": "real_ocr", "retained": 5 + index % 3,
                     "retained_partial": 6, "spurious": 4, "hypothesis_entities": 10})
        for generator in ("uniform-fitted", "clustered-fitted"):
            for k in (0, 1):
                rows.append({**base, "condition": f"{generator}_matched_k{k:02d}",
                             "retained": 1 + (index + k) % 2, "retained_partial": 2,
                             "spurious": 8, "hypothesis_entities": 10})
    propagation = tmp_path / "prop" / "per_document.csv"
    write_csv(propagation, rows)
    calibration = tmp_path / "cal" / "per_document.csv"
    write_csv(calibration, [
        {"document_id": d, "target_kind": "matched", "target_cer": 0.4, "generator": g,
         "converged": "True"}
        for d in documents for g in ("uniform-fitted", "clustered-fitted")
    ])
    structure = tmp_path / "es" / "summary.json"
    structure.parent.mkdir()
    structure.write_text(json.dumps({"contributor_split": {
        "train": [t for t, s in TEMPLATES.items() if s == "train"],
        "held_out": [t for t, s in TEMPLATES.items() if s == "held_out"],
    }}), encoding="utf-8")
    return documents, propagation.parent, calibration.parent, structure


def _analyze(monkeypatch, tmp_path, inputs, out, *extra):
    _documents, prop, cal, structure = inputs
    return _run(analyze_exchangeability, monkeypatch, [
        "--propagation-dir", prop, "--calibration-dir", cal, "--error-structure", structure,
        "--output-dir", out, "--bootstrap-samples", 200, *extra,
    ])


def _verify(monkeypatch, inputs, out, *extra):
    _documents, prop, cal, structure = inputs
    return _run(verify_exchangeability, monkeypatch, [
        "--exchangeability-dir", out, "--propagation-dir", prop, "--calibration-dir", cal,
        "--error-structure", structure, *extra,
    ])


def test_template_grouping_clusters_by_template_not_by_document(tmp_path, monkeypatch):
    inputs = _exchangeability_inputs(tmp_path)
    out = tmp_path / "ex"
    assert _analyze(monkeypatch, tmp_path, inputs, out, "--group-by", "template") == 0
    gaps = replication_tools.read_csv(out / "gaps.csv")
    pooled = [r for r in gaps if r["split"] == "all"]
    held_out = [r for r in gaps if r["split"] == "held_out"]
    assert pooled and all(r["clusters"] == "4" for r in pooled)
    assert held_out and all(r["clusters"] == "2" and r["documents"] == "6" for r in held_out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["method"]["clusters"].startswith("template (4)")
    assert _verify(monkeypatch, inputs, out, "--group-by", "template") == 0


def test_default_grouping_on_template_rows_degrades_to_documents(tmp_path, monkeypatch):
    """The defect the flag exists for, pinned so a regression is visible."""
    inputs = _exchangeability_inputs(tmp_path)
    out = tmp_path / "ex"
    assert _analyze(monkeypatch, tmp_path, inputs, out) == 0
    gaps = replication_tools.read_csv(out / "gaps.csv")
    assert all(r["clusters"] == "12" for r in gaps if r["split"] == "all")
    assert not [r for r in gaps if r["split"] == "held_out"]


def test_document_restriction_shrinks_the_common_set_in_both_implementations(tmp_path, monkeypatch):
    inputs = _exchangeability_inputs(tmp_path)
    documents = inputs[0]
    keep = tmp_path / "keep.txt"
    keep.write_text("\n".join(documents[:6]) + "\n", encoding="utf-8")
    out = tmp_path / "ex"
    assert _analyze(monkeypatch, tmp_path, inputs, out, "--group-by", "template",
                    "--restrict-documents", keep) == 0
    gaps = replication_tools.read_csv(out / "gaps.csv")
    assert all(r["documents"] == "6" for r in gaps if r["split"] == "all")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["document_restriction"]["documents"] == 6
    assert summary["method"]["documents_common_per_level"]["-1.00/all"] == 6
    assert _verify(monkeypatch, inputs, out, "--group-by", "template",
                   "--restrict-documents", keep) == 0
    # The verifier must notice when it is not told about the restriction.
    assert _verify(monkeypatch, inputs, out, "--group-by", "template") == 1


# --------------------------------------------------------------------------- #
# decision rule and helpers
# --------------------------------------------------------------------------- #
def gap_rows(intervals, split="all"):
    return [{"generator": arm, "split": split, "scope": "all", "metric": "retention",
             "ci_low": str(low), "ci_high": str(high)}
            for arm, (low, high) in zip(ARMS, intervals)]


def test_verdict_holds_when_every_pooled_interval_is_below_zero():
    assert replication_tools.verdict(gap_rows([(-0.15, -0.04)] * 4)) == "HOLDS"


def test_verdict_vanishes_when_every_pooled_interval_contains_zero():
    assert replication_tools.verdict(gap_rows([(-0.05, 0.02)] * 4)) == "VANISHES"


def test_verdict_is_mixed_for_partial_exclusion_and_for_the_wrong_sign():
    assert replication_tools.verdict(gap_rows([(-0.1, -0.02)] * 3 + [(-0.1, 0.01)])) == "MIXED"
    assert replication_tools.verdict(gap_rows([(0.02, 0.1)] * 4)) == "MIXED"


def test_verdict_ignores_held_out_and_needs_all_four_arms():
    rows = gap_rows([(-0.15, -0.04)] * 4) + gap_rows([(-0.2, 0.01)] * 4, split="held_out")
    assert replication_tools.verdict(rows) == "HOLDS"
    assert replication_tools.verdict(gap_rows([(-0.15, -0.04)] * 3)) == "INCOMPLETE"


def test_common_documents_require_every_arm_to_converge(tmp_path):
    path = tmp_path / "cal.csv"
    write_csv(path, [
        {"document_id": "a", "generator": "g1", "converged": "True"},
        {"document_id": "a", "generator": "g2", "converged": "True"},
        {"document_id": "b", "generator": "g1", "converged": "True"},
        {"document_id": "b", "generator": "g2", "converged": "False"},
    ])
    assert replication_tools.common_documents(path) == ["a"]


def test_compare_rows_reports_any_drift(tmp_path):
    committed, new = tmp_path / "c.csv", tmp_path / "n.csv"
    write_csv(committed, [{"id": "a", "x": "0.1"}, {"id": "b", "x": "0.2"}])
    write_csv(new, [{"id": "a", "x": "0.1"}])
    assert replication_tools.compare_rows(new, committed, ["id"]) == []
    write_csv(new, [{"id": "a", "x": "0.10000001"}])
    assert len(replication_tools.compare_rows(new, committed, ["id"])) == 1


def test_same_text_ignores_line_endings_only(tmp_path):
    lf, crlf, other = tmp_path / "lf", tmp_path / "crlf", tmp_path / "other"
    lf.write_bytes(b'{\n  "a": 1\n}')
    crlf.write_bytes(b'{\r\n  "a": 1\r\n}')
    other.write_bytes(b'{\n  "a": 2\n}')
    assert replication_tools.same_text(lf, crlf)
    assert not replication_tools.same_text(lf, other)


def test_smoke_documents_come_from_distinct_groups_at_moderate_cer(tmp_path):
    path = tmp_path / "bench.csv"
    write_csv(path, [{"condition": "c", "document_id": d, "cer": cer} for d, cer in
                     [("a", "0.40"), ("b", "0.41"), ("c", "0.90"), ("d", "0.30")]])
    groups = {"a": "g1", "b": "g1", "c": "g2", "d": "g3"}
    assert replication_tools.smoke_documents(path, "c", groups, n=5) == ["a", "d"]


def test_reference_result_holds_under_the_preregistered_rule():
    gaps = replication_tools.read_csv(ROOT / "results" / "exchangeability_matched" / "gaps.csv")
    assert replication_tools.verdict(gaps) == "HOLDS"


@pytest.mark.skipif(not (ROOT / "results" / "real_ocr_baselines" / "tesseract_handwritten" / "per_document.csv").is_file(),
                    reason="dataset-derived input is not distributed")
def test_summary_renders_with_a_partial_set_of_settings(tmp_path, monkeypatch):
    inputs = _exchangeability_inputs(tmp_path)
    replication = tmp_path / "replication"
    out = replication / "clinocr_poor" / "exchangeability"
    assert _analyze(monkeypatch, tmp_path, inputs, out, "--group-by", "template") == 0
    text = replication_tools.write_summary(replication).read_text(encoding="utf-8")
    assert "| reference |" in text and "HOLDS" in text
    assert "| clinocr_poor |" in text and "INCOMPLETE" in text  # two arms only
    assert "NOT RUN / FAILED" in text  # the settings that have no output
    assert "Tesseract transcripts" in text


def test_sha_matches_reads_a_dotted_manifest_key(tmp_path):
    data = tmp_path / "data.csv"
    data.write_bytes(b"a,b\r\n1,2\r\n")
    import hashlib

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"outputs": {"per_document_sha256":
                                                hashlib.sha256(data.read_bytes()).hexdigest()}}))
    assert replication_tools.main(["sha-matches", str(data), str(manifest),
                                   "outputs.per_document_sha256"]) == 0
    data.write_bytes(b"a,b\n1,2\n")
    assert replication_tools.main(["sha-matches", str(data), str(manifest),
                                   "outputs.per_document_sha256"]) == 1
