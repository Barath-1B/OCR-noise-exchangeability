"""Degeneracy and correctness checks for the OCR->entity propagation metric.

The first three tests are the empty-set and constant-predictor conditions from
`tests/test_metric_degeneracy.py` applied to this project's newest metric, before
it is reported. A metric that returns a fixed value regardless of the pipeline is
exactly what that battery exists to catch, and a new metric gets audited on the
way in rather than after it reaches a manuscript.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_ocr_propagation import (  # noqa: E402
    clustered_bootstrap,
    entity_multiset,
    propagation_counts,
    summarize,
)


def entity(text, label="Antibiotic", start=0):
    return {"text": text, "label": label, "start": start, "end": start + len(text)}


# ---------------------------------------------------------------------------
# Degeneracy conditions
# ---------------------------------------------------------------------------


def test_identical_input_retains_everything():
    """A hypothesis equal to the reference must lose nothing and invent nothing."""
    entities = [entity("amoxicillin"), entity("metformin", start=20)]
    counts = propagation_counts(entities, entities, "all")
    assert counts["retention"] == 1.0
    assert counts["lost"] == 0
    assert counts["spurious"] == 0


def test_empty_hypothesis_loses_everything_without_inventing():
    """Total OCR failure is retention 0.0, not a spurious entity."""
    counts = propagation_counts([entity("amoxicillin")], [], "all")
    assert counts["retention"] == 0.0
    assert counts["lost"] == 1
    assert counts["spurious"] == 0
    # No hypothesis entities means precision has no denominator and must not be
    # reported as 0.0, which would read as "the extractor was wrong" rather than
    # "there was nothing to be right or wrong about".
    assert counts["precision"] is None


def test_empty_reference_yields_no_retention_rate():
    """The empty-set condition: a document with nothing to lose has no rate.

    Returning 0.0 here would drag every corpus aggregate toward zero using
    documents that never contained an entity -- a forced value in the sense of
    the degeneracy battery.
    """
    counts = propagation_counts([], [entity("aspirin")], "all")
    assert counts["retention"] is None
    assert counts["reference_entities"] == 0
    assert counts["spurious"] == 1
    assert counts["spurious_share"] == 1.0


def test_substitution_is_one_loss_and_one_spurious():
    """The LASA-shaped failure: a drug replaced by a different drug."""
    counts = propagation_counts([entity("lisinopril")], [entity("losartan")], "all")
    assert counts["retained"] == 0
    assert counts["lost"] == 1
    assert counts["spurious"] == 1
    assert counts["retention"] == 0.0


# ---------------------------------------------------------------------------
# Counting behaviour
# ---------------------------------------------------------------------------


def test_repeated_mentions_are_counted_as_a_multiset():
    """Three mentions, two destroyed, is a loss of two -- not of zero.

    A set-based metric would score this 1.0 because the drug still appears
    somewhere, which is the failure mode this multiset exists to avoid.
    """
    reference = [entity("metformin", start=i * 20) for i in range(3)]
    hypothesis = [entity("metformin")]
    counts = propagation_counts(reference, hypothesis, "all")
    assert counts["reference_entities"] == 3
    assert counts["retained"] == 1
    assert counts["lost"] == 2
    assert counts["retention"] == pytest.approx(1 / 3)


def test_normalization_collapses_punctuation_and_case():
    """"Metformin," and "metformin" are one mention, not a loss plus a spurious."""
    counts = propagation_counts([entity("Metformin,")], [entity("metformin")], "all")
    assert counts["retained"] == 1
    assert counts["lost"] == 0
    assert counts["spurious"] == 0


def test_boundary_shift_is_partial_not_hallucination():
    """OCR merging a neighbouring word must not be counted as an invented entity.

    Observed in AMR_029: reference "104bpm" against hypothesis
    "104bpmregulargood". Strict scoring calls that one loss plus one
    hallucination; both halves are wrong.
    """
    counts = propagation_counts([entity("104 bpm")], [entity("104 bpm regular good")], "all")
    assert counts["retained"] == 0, "strict match should still fail"
    assert counts["partial"] == 1
    assert counts["unrelated_spurious"] == 0
    assert counts["retention"] == 0.0
    assert counts["retention_partial"] == 1.0


def test_genuine_hallucination_is_not_credited_as_partial():
    """An entity with no textual basis in the page stays counted as invented."""
    counts = propagation_counts([entity("amoxicillin")], [entity("artemether lunefantrine")], "all")
    assert counts["partial"] == 0
    assert counts["unrelated_spurious"] == 1
    assert counts["retention_partial"] == 0.0


def test_partial_matching_is_one_to_one():
    """One spurious entity cannot excuse two separate losses."""
    reference = [entity("metformin"), entity("metformin dose", start=30)]
    hypothesis = [entity("metformin dosexx")]
    counts = propagation_counts(reference, hypothesis, "all")
    assert counts["partial"] == 1
    assert counts["retained_partial"] <= counts["reference_entities"]


def test_short_strings_cannot_establish_a_partial_match():
    """"1" is a substring of half the corpus; containment needs a length floor."""
    counts = propagation_counts([entity("1")], [entity("1961")], "all")
    assert counts["partial"] == 0
    assert counts["unrelated_spurious"] == 1


def test_medication_scope_excludes_non_medication_labels():
    reference = [entity("amoxicillin"), entity("artery", label="Anatomy", start=20)]
    assert sum(entity_multiset(reference, "all").values()) == 2
    assert sum(entity_multiset(reference, "medication").values()) == 1


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def row(document_id, group, reference, retained, spurious=0, partial=0):
    return {
        "document_id": document_id,
        "group": group,
        "reference_entities": reference,
        "hypothesis_entities": retained + spurious,
        "retained": retained,
        "lost": reference - retained,
        "spurious": spurious,
        "partial": partial,
        "unrelated_spurious": spurious - partial,
        "retained_partial": retained + partial,
        "retention": retained / reference if reference else None,
    }


def test_corpus_retention_is_micro_averaged():
    """Sum of numerators over sum of denominators, matching the CER/WER convention.

    A macro average over documents would let a one-entity document weigh as much
    as a fifty-entity one.
    """
    rows = [row("a", "g1", 10, 1), row("b", "g1", 1, 1)]
    result = summarize(rows, samples=100)
    assert result["reference_entities"] == 11
    assert result["retained"] == 2
    assert result["corpus_retention"]["point"] == pytest.approx(2 / 11)


def test_documents_without_reference_entities_do_not_move_the_rate():
    with_empty = summarize([row("a", "g1", 4, 2), row("b", "g1", 0, 0)], samples=100)
    without_empty = summarize([row("a", "g1", 4, 2)], samples=100)
    assert with_empty["corpus_retention"]["point"] == without_empty["corpus_retention"]["point"]
    assert with_empty["documents"] == 2
    assert with_empty["documents_with_reference_entities"] == 1


def test_bootstrap_clusters_by_group_not_document():
    """Twelve documents from two contributors resample as two clusters."""
    rows = [row(f"d{i}", "writer_a", 5, 5) for i in range(6)]
    rows += [row(f"d{i + 6}", "writer_b", 5, 0) for i in range(6)]
    result = clustered_bootstrap(rows, "retained", "reference_entities", samples=500)
    assert result["clusters"] == 2
    assert result["point"] == pytest.approx(0.5)
    # With only two clusters, and one perfect and one total failure, the interval
    # must reach both extremes. A document-level bootstrap over 12 rows would
    # produce a far tighter and dishonest interval.
    low, high = result["ci95"]
    assert low == pytest.approx(0.0)
    assert high == pytest.approx(1.0)


def test_ungrouped_rows_cluster_as_single_documents():
    rows = [row(f"d{i}", "", 2, 1) for i in range(5)]
    result = clustered_bootstrap(rows, "retained", "reference_entities", samples=200)
    assert result["clusters"] == 5
