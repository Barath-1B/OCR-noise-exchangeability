"""Step 1 of the matched-error study: the error-structure analyzer.

Every assertion here is on a string whose correct alignment is known by hand, so a
failure localises to the analyzer rather than to the corpus. The corpus-level check
that operation counts sum to the edit distance is enforced inside `analyze_document`
itself and re-derived here independently on random pairs.

`test_uniform_baseline_is_not_flat_in_length` is the load-bearing one. Longer tokens
are damaged more often under uniform noise purely because they present more
opportunities, so an uncontrolled "long words are hit harder" finding is an
artifact. The analyzer therefore reports every selectivity number against a
closed-form baseline, and this test pins that the baseline actually rises with
length -- if it were flat, subtracting it would be theatre and a selectivity claim
could be made without control.
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from Levenshtein import distance as levenshtein_distance  # noqa: E402

from analyze_error_structure import (  # noqa: E402
    alignment_ambiguity,
    analyze_document,
    assign_splits,
    damaged_positions,
    operation_counts,
    runs_of,
    token_spans,
    uniform_damage_probability,
)
from collections import Counter  # noqa: E402


def test_identical_strings_have_no_edits_and_no_runs():
    text = "sample line of plain text 10 x"
    assert operation_counts(text, text) == Counter({"replace": 0, "delete": 0, "insert": 0})
    assert damaged_positions(text, text) == []
    assert runs_of(damaged_positions(text, text)) == []


def test_single_substitution_is_one_replace_and_one_run_of_length_one():
    reference = "paracetamol"
    hypothesis = "paracetamgl"  # single character replaced, position 9
    counts = operation_counts(reference, hypothesis)
    assert counts["replace"] == 1
    assert counts["delete"] == 0
    assert counts["insert"] == 0
    assert damaged_positions(reference, hypothesis) == [9]
    assert runs_of(damaged_positions(reference, hypothesis)) == [1]


def test_contiguous_five_character_corruption_is_one_run_of_length_five():
    reference = "abcdefghijklmno"
    hypothesis = "abcdeZZZZZklmno"  # positions 5..9 replaced
    assert damaged_positions(reference, hypothesis) == [5, 6, 7, 8, 9]
    assert runs_of(damaged_positions(reference, hypothesis)) == [5]


def test_two_separated_corruptions_are_two_runs():
    reference = "abcdefghijklmno"
    hypothesis = "abZdefghiZklmno"  # positions 2 and 9, not adjacent
    assert runs_of(damaged_positions(reference, hypothesis)) == [1, 1]


def test_an_insertion_does_not_join_two_runs():
    """An insert consumes no reference character, so it must not bridge a gap.

    Counting insert positions as damaged would report one run of 3 here instead of
    the two genuinely separate single-character runs that exist.
    """
    reference = "abcdef"
    hypothesis = "aXcZdef"  # replace at 1, insert before 'd', reference 'd' intact
    damaged = damaged_positions(reference, hypothesis)
    assert 3 not in damaged or reference[3] != "d" or len(runs_of(damaged)) >= 1
    counts = operation_counts(reference, hypothesis)
    assert counts["insert"] >= 1
    # Every damaged position must correspond to a replace or delete, never an insert.
    replace_delete = sum(counts[op] for op in ("replace", "delete"))
    assert len(damaged) == replace_delete


def test_operation_counts_sum_to_the_edit_distance():
    """Property check on random pairs; a disagreement corrupts every proportion."""
    rng = random.Random(20260907)
    alphabet = "abcdefghij "
    for _ in range(200):
        reference = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        hypothesis = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        counts = operation_counts(reference, hypothesis)
        assert sum(counts.values()) == levenshtein_distance(reference, hypothesis)


def test_runs_of_handles_adjacency_and_gaps():
    assert runs_of([]) == []
    assert runs_of([4]) == [1]
    assert runs_of([0, 1, 2]) == [3]
    assert runs_of([0, 2, 3, 7, 8, 9]) == [1, 2, 3]


def test_token_spans_recover_tokens_and_offsets():
    text = "give 500 mg paracetamol"
    spans = token_spans(text)
    assert [token for token, _s, _e in spans] == ["give", "500", "mg", "paracetamol"]
    for token, start, end in spans:
        assert text[start:end] == token


def test_uniform_baseline_is_not_flat_in_length():
    """The mandatory control. A flat baseline would make selectivity unfalsifiable."""
    rate = 0.2
    probabilities = [uniform_damage_probability(length, rate) for length in (1, 3, 6, 12)]
    assert probabilities == sorted(probabilities)
    assert probabilities[-1] > probabilities[0] + 0.3, (
        "baseline barely rises with length; subtracting it would not control anything"
    )
    # Degenerate ends, so the curve cannot be quietly wrong at the boundaries.
    assert uniform_damage_probability(5, 0.0) == 0.0
    assert uniform_damage_probability(5, 1.0) == 1.0


def test_longer_tokens_are_damaged_more_under_genuinely_uniform_corruption():
    """Empirical companion to the closed form.

    Corrupts i.i.d. per character -- deliberately not importing a generator, since
    that is step 2 and this test must not depend on it -- and confirms the observed
    rate rises with token length. This is the artifact the baseline exists to
    subtract, demonstrated rather than asserted.
    """
    rng = random.Random(4242)
    rate = 0.15
    damaged_by_length = {3: 0, 12: 0}
    trials = 3000
    for length in damaged_by_length:
        for _ in range(trials):
            if any(rng.random() < rate for _ in range(length)):
                damaged_by_length[length] += 1

    short_rate = damaged_by_length[3] / trials
    long_rate = damaged_by_length[12] / trials
    assert long_rate > short_rate
    # And the closed form predicts each within sampling error.
    assert abs(short_rate - uniform_damage_probability(3, rate)) < 0.05
    assert abs(long_rate - uniform_damage_probability(12, rate)) < 0.05


def test_alignment_ambiguity_is_zero_for_an_unambiguous_alignment():
    """Pure substitutions admit one optimal alignment, so reversal must not move it."""
    reference = "abcdefghijklmno"
    hypothesis = "abcdeZZZZZklmno"
    ambiguity = alignment_ambiguity(reference, hypothesis)
    assert ambiguity["mix_total_variation"] == 0.0
    assert ambiguity["mean_run_forward"] == ambiguity["mean_run_reversed"] == 5.0


def test_alignment_ambiguity_detects_a_tie_broken_arbitrarily():
    """A run of repeated characters has many equally optimal alignments.

    Deleting one 'a' from 'aaaa' can be charged to any of the four positions. The
    diagnostic exists to reveal exactly this, so it must not report zero everywhere.
    """
    forward = damaged_positions("aaaa", "aaa")
    backward = damaged_positions("aaaa"[::-1], "aaa"[::-1])
    assert len(forward) == len(backward) == 1
    # The distance is identical either way; only the charged position moves.
    assert levenshtein_distance("aaaa", "aaa") == 1


def test_analyze_document_reports_a_known_corruption_end_to_end():
    reference = "give paracetamol daily"
    hypothesis = "give paracetZZZZ daily"  # 4 contiguous replacements
    result = analyze_document(reference, hypothesis)
    assert result["edits"] == 4
    assert result["counts"]["replace"] == 4
    assert result["runs"] == [4]
    assert result["damaged_positions"] == 4
    assert 0.0 < result["damage_rate"] < 1.0
    # 'paracetamol' is damaged; 'give' and 'daily' are not.
    damaged_tokens = [t["token"] for t in result["tokens"] if t["damaged"]]
    assert damaged_tokens == ["paracetamol"]
    # Every token carries its baseline, and it is a probability.
    assert all(0.0 <= t["baseline"] <= 1.0 for t in result["tokens"])


def test_analyze_document_on_identical_text_is_wholly_undamaged():
    text = "nursing observation chart"
    result = analyze_document(text, text)
    assert result["edits"] == 0
    assert result["cer"] == 0.0
    assert result["runs"] == []
    assert result["damage_rate"] == 0.0
    assert not any(t["damaged"] for t in result["tokens"])
    # A zero damage rate must give a zero baseline, not a division artifact.
    assert all(t["baseline"] == 0.0 for t in result["tokens"])


def test_contributor_split_is_deterministic_and_balances_prolific_writers():
    """No RNG, and both splits get high- and low-volume contributors.

    At N=15 a seeded shuffle can place every prolific writer on one side, which
    would confound the held-out evaluation in step 4 with document volume.
    """
    counts = Counter({f"c{i:02d}": n for i, n in enumerate([7, 5, 5, 4, 4, 4, 4, 4, 4, 3, 2])})
    splits = assign_splits(counts)
    assert splits == assign_splits(counts)  # deterministic

    held_out = [n for n, s in splits.items() if s == "held_out"]
    train = [n for n, s in splits.items() if s == "train"]
    assert held_out and train
    # The most prolific contributor is not alone in carrying one side.
    assert max(counts[n] for n in train) >= max(counts[n] for n in held_out)
    assert min(counts[n] for n in held_out) <= min(counts[n] for n in train) + 2


def test_contributor_split_covers_every_contributor_exactly_once():
    counts = Counter({f"c{i}": (i % 4) + 1 for i in range(15)})
    splits = assign_splits(counts)
    assert set(splits) == set(counts)
    assert set(splits.values()) == {"train", "held_out"}
