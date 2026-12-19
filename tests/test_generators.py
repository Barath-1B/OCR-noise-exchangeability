"""Step 2 of the matched-error study: the error generators.

The build plan asks for a specific verification shape: a generator asked for an
operation mix and a run-length distribution must produce output whose *measured*
mix and distribution match the request. So step 1's analyzer measures step 2's
generator here. Nothing checks a generator against its own arithmetic, which is
the defect `src/injection/uniform_injector.py` carries -- it reports an
`actual_cer` it assumed rather than one it measured.

Structural assertions run on space-free text on purpose. `normalize_text` collapses
whitespace, so a deletion beside a space can remove an edit from the measurement for
reasons that have nothing to do with the generator. Space-free text isolates the
property under test; a separate test covers realistic text with spaces.
"""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_error_structure import (  # noqa: E402
    damaged_positions,
    mix_proportions,
    operation_counts,
    runs_of,
)

from src.pipeline.real_ocr import normalize_text  # noqa: E402
from src.simulation.generators import (  # noqa: E402
    ClusteredGenerator,
    ErrorProfile,
    UniformGenerator,
    build_generator,
)

# A realistic real-OCR mix, close to what step 1 measured on the corpus
# (replace 31.7 / delete 39.4 / insert 29.0).
REAL_MIX = {"replace": 0.317, "delete": 0.394, "insert": 0.290}

# A run-length distribution with the shape step 1 recovered: mostly short, a tail.
REAL_RUNS = {1: 1641, 2: 991, 3: 606, 4: 413, 5: 257, 6: 140, 7: 135, 8: 75, 9: 57, 10: 52}

# Long enough that proportions are stable, and free of spaces so that normalization
# cannot silently absorb an edit.
TEXT = ("thepatientwasgivenparacetamolfivehundredmilligramsorallytwicedailyfor"
        "sevendaysandreviewedintheoutpatientclinicfollowingdischargefromtheward") * 4


def profile(runs=None):
    return ErrorProfile(operation_mix=REAL_MIX, run_lengths=runs)


def measure(original, corrupted):
    """Everything step 1 measures, applied to a generator's output."""
    counts = operation_counts(original, corrupted)
    damaged = damaged_positions(original, corrupted)
    runs = runs_of(damaged)
    return {
        "mix": mix_proportions(counts),
        "damage_rate": len(damaged) / len(original),
        "runs": runs,
        "mean_run": sum(runs) / len(runs) if runs else 0.0,
    }


# --------------------------------------------------------------------------- #
# determinism and RNG hygiene
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,runs", [("uniform", None), ("clustered", REAL_RUNS)])
def test_same_seed_reproduces_byte_identical_output(name, runs):
    generator = build_generator(name, profile(runs))
    first = generator.corrupt(TEXT, 0.3, random.Random(20260907))
    second = generator.corrupt(TEXT, 0.3, random.Random(20260907))
    assert first == second
    assert first != TEXT


@pytest.mark.parametrize("name,runs", [("uniform", None), ("clustered", REAL_RUNS)])
def test_different_seeds_give_different_realizations(name, runs):
    generator = build_generator(name, profile(runs))
    first = generator.corrupt(TEXT, 0.3, random.Random(1))
    second = generator.corrupt(TEXT, 0.3, random.Random(2))
    assert first != second


def test_corrupting_does_not_touch_the_module_global_rng():
    """The recorded hazard in uniform_injector: it calls random.seed() internally.

    That perturbs every other consumer of `random` in the process, so an unrelated
    seeded computation downstream silently changes. Pinned here so no generator in
    this package reintroduces it.
    """
    random.seed(99)
    expected = [random.random() for _ in range(5)]

    random.seed(99)
    UniformGenerator(profile()).corrupt(TEXT, 0.3, random.Random(7))
    ClusteredGenerator(profile(REAL_RUNS)).corrupt(TEXT, 0.3, random.Random(7))
    assert [random.random() for _ in range(5)] == expected


# --------------------------------------------------------------------------- #
# the generator reproduces what it was asked for, as measured by step 1
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,runs", [("uniform", None), ("clustered", REAL_RUNS)])
def test_realized_damage_rate_is_close_to_the_request(name, runs):
    generator = build_generator(name, profile(runs))
    for requested in (0.1, 0.25, 0.4):
        corrupted = generator.corrupt(TEXT, requested, random.Random(11))
        realized = measure(TEXT, corrupted)["damage_rate"]
        assert abs(realized - requested) < 0.06, (
            f"{name} asked for {requested}, realized {realized:.3f}"
        )


@pytest.mark.parametrize("name,runs", [("uniform", None), ("clustered", REAL_RUNS)])
def test_measured_operation_mix_tracks_the_requested_mix(name, runs):
    """Measured by re-alignment, not by counting what the generator intended.

    Tolerance is real: an optimal alignment of a corrupted string need not recover
    the exact operations that produced it, which is the same ambiguity step 1
    quantifies with its reversal diagnostic.
    """
    generator = build_generator(name, profile(runs))
    measured = measure(TEXT, generator.corrupt(TEXT, 0.25, random.Random(5)))["mix"]
    for operation, requested in REAL_MIX.items():
        assert abs(measured[operation] - requested) < 0.15, (
            f"{name}: {operation} requested {requested}, measured {measured[operation]:.3f}"
        )


def test_clustered_generator_reproduces_the_requested_mean_run_length():
    """Measured, so the tolerance absorbs the aligner's fragmentation.

    The measured mean sits below the requested mean by construction -- see
    `test_realignment_under_measures_applied_run_length` -- so the direction is
    asserted as well as the magnitude. Step 3 calibrates against measured
    properties, which is what makes a one-sided gap acceptable here.
    """
    requested_mean = sum(k * v for k, v in REAL_RUNS.items()) / sum(REAL_RUNS.values())
    generator = ClusteredGenerator(profile(REAL_RUNS))
    measured = measure(TEXT, generator.corrupt(TEXT, 0.25, random.Random(13)))["mean_run"]
    assert measured < requested_mean
    assert abs(measured - requested_mean) < 1.0, (
        f"requested mean run {requested_mean:.2f}, measured {measured:.2f}"
    )


def test_clustered_damage_is_measurably_more_clustered_than_uniform():
    """The property that separates G2 from G1, and the whole point of having both.

    Asserted over several seeds rather than one. The separation is real but narrower
    than it looks, because re-alignment under-measures run length for the clustered
    arm -- see `test_realignment_under_measures_applied_run_length`. A single-seed
    threshold here would be flaky rather than informative.
    """
    uniform_means, clustered_means = [], []
    for seed in range(6):
        uniform = measure(TEXT, UniformGenerator(profile()).corrupt(TEXT, 0.25, random.Random(seed)))
        clustered = measure(
            TEXT, ClusteredGenerator(profile(REAL_RUNS)).corrupt(TEXT, 0.25, random.Random(seed))
        )
        assert clustered["mean_run"] > uniform["mean_run"], (
            f"seed {seed}: clustered {clustered['mean_run']:.2f} "
            f"not above uniform {uniform['mean_run']:.2f}"
        )
        uniform_means.append(uniform["mean_run"])
        clustered_means.append(clustered["mean_run"])

    pooled_uniform = sum(uniform_means) / len(uniform_means)
    pooled_clustered = sum(clustered_means) / len(clustered_means)
    assert pooled_clustered / pooled_uniform > 1.2, (
        f"clustered {pooled_clustered:.2f} vs uniform {pooled_uniform:.2f}"
    )
    # And uniform damage really is near-isolated: runs of 1 dominate.
    last_uniform = measure(TEXT, UniformGenerator(profile()).corrupt(TEXT, 0.25, random.Random(3)))
    ones = sum(1 for r in last_uniform["runs"] if r == 1) / len(last_uniform["runs"])
    assert ones > 0.6, f"uniform runs are not isolated enough: {ones:.2f} of length 1"


def test_uniform_generator_leaves_no_long_runs():
    uniform = measure(TEXT, UniformGenerator(profile()).corrupt(TEXT, 0.2, random.Random(21)))
    assert max(uniform["runs"]) <= 6, (
        f"uniform corruption produced a run of {max(uniform['runs'])}; that is clustering"
    )


def applied_runs(original: str, corrupted: str) -> list[int]:
    """Run lengths of the damage actually applied, for pure-replacement profiles.

    Replacement preserves length, so damaged positions are exactly the positions
    where the two strings differ. This reads the generator's placement directly
    instead of through an aligner, which is the only way to test placement without
    the aligner's tie-breaking in the way.
    """
    assert len(original) == len(corrupted), "caller must use a pure-replacement profile"
    return runs_of([i for i, (a, b) in enumerate(zip(original, corrupted)) if a != b])


def test_clustered_runs_stay_separated_by_an_intact_character():
    """Adjacent runs are one longer run, and would distort the fitted distribution.

    Checked on the applied damage. Two runs placed adjacently would show up here as
    a single run of 6.
    """
    only_threes = ErrorProfile(operation_mix={"replace": 1.0, "delete": 0.0, "insert": 0.0},
                               run_lengths={3: 1.0})
    corrupted = ClusteredGenerator(only_threes).corrupt(TEXT, 0.2, random.Random(8))
    runs = applied_runs(TEXT, corrupted)
    # Every run is the requested length, except at most one trimmed by the budget.
    short = [length for length in runs if length != 3]
    assert len(short) <= 1 and all(length < 3 for length in short), (
        f"expected runs of 3 with at most one short remainder, got {sorted(set(runs))}"
    )


def test_realignment_under_measures_applied_run_length():
    """A limitation of the measurement, pinned so it is not mistaken for a result.

    `editops` returns a cheapest alignment, which need not be the one that actually
    produced the text. Damage applied as clean, separated runs of 3 is recovered as
    a mixture of runs of 1, 2 and 3 -- and the aligner accounts for *fewer* damaged
    positions than were applied, because a cheaper explanation exists once
    replacement characters coincide with their neighbours.

    So the measurement under-states both the amount of damage and its clustering.
    The applied structure is exact; the measured structure is a lower bound on both.

    This does not bias the study's comparison -- step 1 measures real OCR through
    the same aligner, so both arms are under-measured the same way, and step 3
    calibrates on measured CER for exactly that reason. It does mean a measured
    run-length distribution must never be reported as the true one.
    """
    only_threes = ErrorProfile(operation_mix={"replace": 1.0, "delete": 0.0, "insert": 0.0},
                               run_lengths={3: 1.0})
    corrupted = ClusteredGenerator(only_threes).corrupt(TEXT, 0.2, random.Random(8))

    applied = applied_runs(TEXT, corrupted)
    measured = runs_of(damaged_positions(TEXT, corrupted))

    assert set(applied) <= {3, 2, 1} and applied.count(3) >= 30
    assert sum(measured) <= sum(applied), (
        "the aligner cannot account for more damage than was applied"
    )
    assert min(measured) < 3, "expected the aligner to fragment at least one run"
    assert (sum(measured) / len(measured)) < (sum(applied) / len(applied)), (
        "measured mean run should be below applied mean run"
    )


# --------------------------------------------------------------------------- #
# realistic text, and degenerate inputs
# --------------------------------------------------------------------------- #
def test_generators_work_on_normalized_clinical_text():
    text = normalize_text(
        "NURSING OBSERVATION CHART\nPatient name: E.J\nAge/Sex: 41/F\n"
        "Give paracetamol 500 mg orally twice daily for seven days."
    )
    for name, runs in (("uniform", None), ("clustered", REAL_RUNS)):
        corrupted = build_generator(name, profile(runs)).corrupt(text, 0.3, random.Random(2))
        assert corrupted != text
        # Output must survive re-normalization without changing, or the measured
        # CER would depend on when normalization is applied.
        assert normalize_text(corrupted) == normalize_text(normalize_text(corrupted))


@pytest.mark.parametrize("name,runs", [("uniform", None), ("clustered", REAL_RUNS)])
def test_zero_rate_and_empty_text_are_pass_throughs(name, runs):
    generator = build_generator(name, profile(runs))
    assert generator.corrupt(TEXT, 0.0, random.Random(1)) == TEXT
    assert generator.corrupt("", 0.5, random.Random(1)) == ""


def test_full_damage_rate_does_not_crash_or_overrun():
    for name, runs in (("uniform", None), ("clustered", REAL_RUNS)):
        corrupted = build_generator(name, profile(runs)).corrupt(TEXT, 1.0, random.Random(4))
        assert isinstance(corrupted, str)


# --------------------------------------------------------------------------- #
# profile validation and loading
# --------------------------------------------------------------------------- #
def test_profile_rejects_incoherent_mixes():
    with pytest.raises(ValueError):
        ErrorProfile(operation_mix={"replace": 1.0})  # missing operations
    with pytest.raises(ValueError):
        ErrorProfile(operation_mix={"replace": 0.0, "delete": 0.0, "insert": 0.0})
    with pytest.raises(ValueError):
        # All insertions: no reference position is ever damaged, so a damage rate
        # would be unreachable and the calibration search could never converge.
        ErrorProfile(operation_mix={"replace": 0.0, "delete": 0.0, "insert": 1.0})
    with pytest.raises(ValueError):
        ErrorProfile(operation_mix=REAL_MIX, run_lengths={0: 1.0})


def test_clustered_generator_requires_a_run_distribution():
    with pytest.raises(ValueError):
        ClusteredGenerator(profile(None))


def test_build_generator_rejects_an_unknown_name():
    with pytest.raises(ValueError):
        build_generator("gaussian", profile())


def test_profile_loads_the_committed_step_one_summary():
    """Ties G2's parameters to a committed artifact rather than to numbers retyped here."""
    summary = ROOT / "results" / "error_structure" / "summary.json"
    if not summary.is_file():  # pragma: no cover - results generated separately
        pytest.skip("results/error_structure/summary.json has not been generated")
    loaded = ErrorProfile.from_summary(summary, split="train")
    assert set(loaded.operation_mix) >= {"replace", "delete", "insert"}
    assert loaded.run_lengths and max(loaded.run_lengths) > 10
    # Fitted on training contributors only; step 4 evaluates on held-out ones.
    corpus = ErrorProfile.from_summary(summary, split="corpus")
    assert loaded.operation_mix != corpus.operation_mix
    with pytest.raises(KeyError):
        ErrorProfile.from_summary(summary, split="not_a_split")


def test_the_four_ablation_arms_cross_placement_with_mix():
    """The 2x2 the build plan asks for: CER only, +mix, +clustering, +both.

    Both mixes must keep the same run-length distribution, or the crossing is not
    clean: swapping the mix would also change clustering and the ablation could not
    attribute anything to either factor.
    """
    from src.simulation.generators import (
        NAIVE_MIX,
        ClusteredGenerator,
        UniformGenerator,
        arm_names,
        build_arm,
    )

    fitted = ErrorProfile(operation_mix=REAL_MIX, run_lengths=REAL_RUNS)
    assert set(arm_names()) == {
        "uniform-fitted", "clustered-fitted", "uniform-naive", "clustered-naive",
    }

    built = {arm: build_arm(arm, fitted) for arm in arm_names()}
    for arm, generator in built.items():
        placement, _, mix = arm.partition("-")
        expected = UniformGenerator if placement == "uniform" else ClusteredGenerator
        assert isinstance(generator, expected), f"{arm} has the wrong placement"
        source = REAL_MIX if mix == "fitted" else NAIVE_MIX
        total = sum(source.values())
        for operation, share in source.items():
            assert generator.profile.normalized_mix[operation] == pytest.approx(share / total)
        # Run lengths are held constant across mixes, so the crossing is clean.
        assert generator.profile.run_lengths == REAL_RUNS

    # The naive mix must actually be substitution-dominant, or it does not stand for
    # the practice the paper tests.
    assert NAIVE_MIX["replace"] > 0.5
    assert NAIVE_MIX["replace"] > REAL_MIX["replace"]
    assert NAIVE_MIX["delete"] < REAL_MIX["delete"]

    with pytest.raises(ValueError):
        build_arm("uniform-invented", fitted)
    with pytest.raises(ValueError):
        build_arm("gaussian-naive", fitted)
