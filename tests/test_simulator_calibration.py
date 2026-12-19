"""Step 3 of the matched-error study: per-document CER calibration.

The build plan names the test that matters: "naive single-shot targeting
undershoots (measured: 55.5% -> 41.2%); the calibrated search must land inside
tolerance. That contrast is the test." It is `test_calibration_beats_naive_targeting`
below, and it re-measures the shortfall rather than citing it.

Everything else here guards the ways a calibration can quietly lie: converging on a
target it never reached, matching the corpus mean while individual documents miss,
or returning a rate that does not reproduce when re-run.
"""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_simulator_calibration import (  # noqa: E402
    calibrate,
    mean_cer_at,
    measured_cer,
    seed_for,
)

from src.pipeline.real_ocr import normalize_text  # noqa: E402
from src.simulation.generators import ErrorProfile, build_generator  # noqa: E402

REAL_MIX = {"replace": 0.317, "delete": 0.394, "insert": 0.290}
REAL_RUNS = {1: 1641, 2: 991, 3: 606, 4: 413, 5: 257, 6: 140, 7: 135, 8: 75, 9: 57, 10: 52}

REFERENCE = normalize_text(
    "nursing observation chart patient name age sex temperature pulse respiration "
    "blood pressure give paracetamol five hundred milligrams orally twice daily for "
    "seven days and review in the outpatient clinic following discharge from the ward "
    "the patient remained afebrile overnight and tolerated oral intake without nausea"
)


def profile(runs=None):
    return ErrorProfile(operation_mix=REAL_MIX, run_lengths=runs)


@pytest.fixture(params=[("uniform", None), ("clustered", REAL_RUNS)], ids=["uniform", "clustered"])
def generator(request):
    name, runs = request.param
    return build_generator(name, profile(runs))


def test_measured_cer_matches_the_benchmark_definition():
    assert measured_cer(REFERENCE, REFERENCE) == 0.0
    assert measured_cer("", "anything") == 0.0
    # One substitution over a known length.
    assert measured_cer("abcdef", "abcdeZ") == pytest.approx(1 / 6)


@pytest.mark.parametrize("target", [0.10, 0.25, 0.40, 0.55])
def test_calibration_lands_within_tolerance(generator, target):
    tag = ("doc", f"{target:.4f}", generator.name)
    result = calibrate(generator, REFERENCE, target, tag)
    assert result["converged"], (
        f"{generator.name} did not reach {target}: closest {result['achieved_cer']:.4f}"
    )
    assert abs(result["achieved_cer"] - target) <= 0.01


@pytest.mark.parametrize("target", [0.10, 0.25, 0.40, 0.55])
def test_calibration_beats_naive_targeting(generator, target):
    """The build plan's contrast, re-measured rather than cited.

    Setting damage_rate = target_cer misses, because insertions add edits without
    consuming a reference position and edits overlap and cancel. The direction of
    the miss is a property of the generator, not a law: these generators overshoot,
    while the substitution-only injector recorded in final/04_EVIDENCE.md
    undershot (55.5% -> 41.2%) because it cannot insert at all. So the assertion is
    on the size of the miss and on calibration closing it, not on its sign.
    """
    tag = ("doc", f"{target:.4f}", generator.name)
    naive = mean_cer_at(generator, REFERENCE, target, tag + ("naive",))
    calibrated = calibrate(generator, REFERENCE, target, tag)

    assert abs(naive - target) > 0.02, (
        f"naive targeting hit {naive:.4f} for target {target}; if a single shot "
        "were this accurate the calibration search would not be needed"
    )
    assert abs(calibrated["achieved_cer"] - target) < abs(naive - target), (
        f"calibration ({calibrated['achieved_cer']:.4f}) is no closer to {target} "
        f"than naive targeting ({naive:.4f})"
    )
    assert calibrated["converged"]


def test_calibrated_rate_reproduces_the_target_on_fresh_draws(generator):
    """A rate that only hits the target on the seeds that chose it is overfitted."""
    target = 0.40
    tag = ("doc", f"{target:.4f}", generator.name)
    rate = calibrate(generator, REFERENCE, target, tag)["damage_rate"]

    fresh = [
        measured_cer(REFERENCE, generator.corrupt(REFERENCE, rate, random.Random(9000 + i)))
        for i in range(20)
    ]
    mean = sum(fresh) / len(fresh)
    assert abs(mean - target) < 0.05, (
        f"calibrated rate {rate:.4f} gives {mean:.4f} on unseen seeds, target {target}"
    )


def test_unreachable_target_is_reported_unconverged_not_silently_accepted():
    """A miss must be recorded. Absorbing it puts an unmatched document downstream.

    A CER of 3.0 cannot be reached by damaging a fraction of the reference at this
    operation mix, so the search must exhaust and say so.
    """
    generator = build_generator("uniform", profile())
    result = calibrate(generator, REFERENCE, 3.0, ("doc", "3.0000", "uniform"))
    assert result["converged"] is False
    assert result["gap"] > 0.01
    assert result["achieved_cer"] < 3.0


def test_calibration_is_deterministic(generator):
    tag = ("doc", "0.2500", generator.name)
    first = calibrate(generator, REFERENCE, 0.25, tag)
    second = calibrate(generator, REFERENCE, 0.25, tag)
    assert first == second


def test_seeds_are_derived_not_sequential():
    """Adding a level or generator must not renumber every other cell's seeds."""
    a = seed_for("AMR_001", "0.5500", "uniform", "realization", 0)
    b = seed_for("AMR_001", "0.5500", "uniform", "realization", 1)
    c = seed_for("AMR_002", "0.5500", "uniform", "realization", 0)
    d = seed_for("AMR_001", "0.4000", "uniform", "realization", 0)
    assert len({a, b, c, d}) == 4
    # Stable across calls, so a re-run reproduces the same realizations.
    assert a == seed_for("AMR_001", "0.5500", "uniform", "realization", 0)


def test_higher_targets_need_higher_damage_rates(generator):
    """Monotonicity is what makes bisection valid; if it fails the search is unsound."""
    rates = [
        calibrate(generator, REFERENCE, target, ("doc", f"{target:.4f}", generator.name))["damage_rate"]
        for target in (0.10, 0.25, 0.40, 0.55)
    ]
    assert rates == sorted(rates), f"damage rate not monotone in target CER: {rates}"


@pytest.mark.parametrize("target", [0.25, 0.40, 0.55])
def test_matched_cer_arms_differ_in_structure_not_in_rate(target):
    """The whole design in one assertion: equal CER, different error structure.

    The two arms converge to nearly the same damage rate, which is correct rather
    than suspicious -- CER counts edits and a run of three replacements costs the
    same three edits as three isolated ones. What must differ is *where* the damage
    sits. If the arms matched on CER and also matched on clustering there would be
    nothing left for the study to compare.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    from analyze_error_structure import damaged_positions, runs_of

    structure = {}
    for name, runs in (("uniform", None), ("clustered", REAL_RUNS)):
        generator = build_generator(name, profile(runs))
        result = calibrate(generator, REFERENCE, target, ("doc", f"{target:.4f}", name))
        assert result["converged"], f"{name} failed to match {target}"
        assert abs(result["achieved_cer"] - target) <= 0.01

        means = []
        for seed in range(8):
            corrupted = generator.corrupt(REFERENCE, result["damage_rate"], random.Random(500 + seed))
            lengths = runs_of(damaged_positions(REFERENCE, corrupted))
            means.append(sum(lengths) / len(lengths))
        structure[name] = sum(means) / len(means)

    assert structure["clustered"] > structure["uniform"] + 0.5, (
        f"at matched CER {target} the arms are not structurally distinct: "
        f"uniform mean run {structure['uniform']:.2f}, "
        f"clustered {structure['clustered']:.2f}"
    )
