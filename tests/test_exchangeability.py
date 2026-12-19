"""Step 5 of the matched-error study: the paired, contributor-clustered gap.

The load-bearing test is `test_pairing_is_narrower_than_independent_bootstrapping`.
Pairing is the study's central statistical choice, and it is only justified if it
actually removes shared variance -- so that is measured here against an
independent-resampling alternative rather than argued in a docstring.

The rest guard the ways a difference-of-ratios can go quietly wrong: losing the
cluster structure, inverting the sign, or reporting an interval that does not
contain its own point estimate.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_exchangeability import (  # noqa: E402
    MATCHED_LEVEL,
    paired_clustered_bootstrap,
    parse_condition,
)

SAMPLES = 2000
SEED = 20260906


def arms(documents, real_rate, sim_rate, entities=10):
    real = {d: (real_rate * entities, entities) for d in documents}
    sim = {d: (sim_rate * entities, entities) for d in documents}
    return real, sim


def test_parse_condition_reads_the_grid_label_scheme():
    parsed = parse_condition("clustered_cer55_k07")
    assert parsed == {
        "generator": "clustered", "level": 0.55, "matched": False, "realization": 7,
    }
    assert parse_condition("uniform_cer10_k00")["level"] == 0.10
    assert parse_condition("real_ocr") is None
    assert parse_condition("nonsense") is None


def test_parse_condition_distinguishes_the_matched_arm():
    """The matched arm has no single level, so it must not parse to a number.

    Its target is each document's own real CER. A label that decayed into a numeric
    level would let it be compared against grid levels as though they were the same
    kind of thing, and would break the unmatched-cell exclusion, whose key has to
    agree with whatever this returns.
    """
    parsed = parse_condition("uniform_matched_k03")
    assert parsed["generator"] == "uniform"
    assert parsed["matched"] is True
    assert parsed["level"] == MATCHED_LEVEL
    assert MATCHED_LEVEL < 0, "the sentinel must not collide with any real CER level"
    assert parse_condition("clustered_matched_k19")["realization"] == 19


def test_identical_arms_give_a_zero_gap():
    documents = [f"d{i}" for i in range(20)]
    real, sim = arms(documents, 0.4, 0.4)
    clusters = [[d] for d in documents]
    result = paired_clustered_bootstrap(clusters, real, sim, SAMPLES, SEED)
    assert result["point"] == pytest.approx(0.0)
    assert result["ci95"][0] <= 0 <= result["ci95"][1]
    assert result["excludes_zero"] is False


def test_gap_is_simulated_minus_real_not_the_reverse():
    """A sign slip here would invert the paper's central claim."""
    documents = [f"d{i}" for i in range(20)]
    real, sim = arms(documents, 0.20, 0.50)
    clusters = [[d] for d in documents]
    result = paired_clustered_bootstrap(clusters, real, sim, SAMPLES, SEED)
    assert result["real"] == pytest.approx(0.20)
    assert result["simulated"] == pytest.approx(0.50)
    assert result["point"] == pytest.approx(0.30)


def test_a_real_difference_excludes_zero():
    documents = [f"d{i}" for i in range(30)]
    real, sim = arms(documents, 0.10, 0.60)
    clusters = [[d] for d in documents]
    result = paired_clustered_bootstrap(clusters, real, sim, SAMPLES, SEED)
    assert result["excludes_zero"] is True
    assert result["ci95"][0] > 0


def test_point_estimate_lies_inside_its_interval():
    rng = np.random.default_rng(1)
    documents = [f"d{i}" for i in range(25)]
    real = {d: (float(rng.integers(0, 8)), 10.0) for d in documents}
    sim = {d: (float(rng.integers(0, 8)), 10.0) for d in documents}
    clusters = [[d] for d in documents]
    result = paired_clustered_bootstrap(clusters, real, sim, SAMPLES, SEED)
    low, high = result["ci95"]
    assert low <= result["point"] <= high


def test_clusters_move_together_and_change_the_interval():
    """Clustering must actually bind. If it did not, the choice of cluster unit
    would be decorative and the interval would understate writer variance."""
    documents = [f"d{i}" for i in range(24)]
    # Three writers of different difficulty, whose GAPS also differ. A constant
    # gap across writers would give both bootstraps zero width and the comparison
    # would be vacuous -- the quantity being resampled is the gap, not retention.
    real, sim = {}, {}
    for index, d in enumerate(documents):
        writer = index % 3
        base = [0.10, 0.40, 0.65][writer]
        gap = [0.05, 0.15, 0.30][writer]
        real[d] = (base * 10, 10.0)
        sim[d] = ((base + gap) * 10, 10.0)

    singletons = [[d] for d in documents]
    grouped = [[d for i, d in enumerate(documents) if i % 3 == w] for w in range(3)]

    flat = paired_clustered_bootstrap(singletons, real, sim, SAMPLES, SEED)
    clustered = paired_clustered_bootstrap(grouped, real, sim, SAMPLES, SEED)

    assert flat["clusters"] == 24
    assert clustered["clusters"] == 3
    assert flat["point"] == pytest.approx(clustered["point"])
    flat_width = flat["ci95"][1] - flat["ci95"][0]
    clustered_width = clustered["ci95"][1] - clustered["ci95"][0]
    assert clustered_width > flat_width, (
        "clustering 24 documents into 3 writers did not widen the interval; "
        f"flat {flat_width:.4f}, clustered {clustered_width:.4f}"
    )


def test_pairing_is_narrower_than_independent_bootstrapping():
    """The justification for pairing, measured.

    The two arms share a corpus, an extractor and a reference entity set, so most
    of the variance in either arm's retention is between documents rather than
    between arms. Pairing cancels that shared component inside each resample;
    resampling the arms independently carries it into the difference twice.

    Constructed so the arms are strongly correlated across documents -- which is
    exactly the real situation -- and the paired interval must come out narrower.
    """
    documents = [f"d{i}" for i in range(30)]
    rng = np.random.default_rng(11)
    real, sim = {}, {}
    for d in documents:
        difficulty = rng.uniform(0.05, 0.9)   # shared between arms
        real[d] = (difficulty * 10, 10.0)
        sim[d] = (min(1.0, difficulty + 0.08) * 10, 10.0)
    clusters = [[d] for d in documents]

    paired = paired_clustered_bootstrap(clusters, real, sim, SAMPLES, SEED)

    # Independent alternative: resample each arm with its own draw.
    numerators_r = np.array([real[d][0] for d in documents])
    denominators = np.array([real[d][1] for d in documents])
    numerators_s = np.array([sim[d][0] for d in documents])
    generator = np.random.default_rng(SEED)
    gaps = np.empty(SAMPLES)
    for index in range(SAMPLES):
        a = generator.integers(0, len(documents), size=len(documents))
        b = generator.integers(0, len(documents), size=len(documents))
        gaps[index] = (numerators_s[b].sum() / denominators[b].sum()
                       - numerators_r[a].sum() / denominators[a].sum())
    low, high = np.percentile(gaps, [2.5, 97.5])

    paired_width = paired["ci95"][1] - paired["ci95"][0]
    independent_width = high - low
    assert paired_width < independent_width, (
        f"pairing did not narrow the interval: paired {paired_width:.4f}, "
        f"independent {independent_width:.4f}"
    )
    # And it should be a large reduction, not a rounding difference.
    assert paired_width < 0.5 * independent_width


def test_empty_and_degenerate_inputs_do_not_fabricate_a_gap():
    assert paired_clustered_bootstrap([], {}, {}, SAMPLES, SEED)["point"] is None
    # Zero denominators everywhere: no rate is defined, so no gap may be reported.
    documents = ["a", "b"]
    zero = {d: (0.0, 0.0) for d in documents}
    result = paired_clustered_bootstrap([[d] for d in documents], zero, zero, SAMPLES, SEED)
    assert result["point"] is None


def test_zero_numerators_are_a_real_zero_not_a_missing_value():
    """Total extraction failure is a measurable outcome, not an absent one.

    From the degeneracy battery's premise: a metric that returns None where the
    honest answer is 0.0 hides the worst case instead of reporting it.
    """
    documents = [f"d{i}" for i in range(10)]
    real = {d: (0.0, 10.0) for d in documents}
    sim = {d: (0.0, 10.0) for d in documents}
    result = paired_clustered_bootstrap([[d] for d in documents], real, sim, SAMPLES, SEED)
    assert result["real"] == 0.0
    assert result["simulated"] == 0.0
    assert result["point"] == 0.0


def test_bootstrap_is_reproducible_for_a_given_seed():
    documents = [f"d{i}" for i in range(15)]
    real, sim = arms(documents, 0.3, 0.45)
    clusters = [[d] for d in documents]
    first = paired_clustered_bootstrap(clusters, real, sim, SAMPLES, SEED)
    second = paired_clustered_bootstrap(clusters, real, sim, SAMPLES, SEED)
    assert first == second


def test_bootstrap_seed_is_stable_across_processes():
    """Regression: the seed was derived from the builtin hash().

    Python randomizes string hashing per process unless PYTHONHASHSEED is fixed, so
    a seed built from hash() changes on every run. The intervals published from this
    analysis were consequently not reproducible, and a re-run of the same code on
    the same inputs disagreed with them.

    The expected value is hardcoded rather than compared against a second call in
    this process -- an in-process comparison would pass under hash() too, which is
    exactly how the defect survived.
    """
    from analyze_exchangeability import BOOTSTRAP_SEED, seed_for

    assert seed_for("uniform", -1.0, "all", "all", "retention") == 980964121
    assert seed_for("clustered-naive", 0.55, "all", "held_out", "retention") == 1133360396
    # Distinct cells get distinct streams.
    assert seed_for("a", 1) != seed_for("a", 2) != seed_for("b", 1)
    # And the study's seed is actually part of it.
    assert seed_for() == BOOTSTRAP_SEED
