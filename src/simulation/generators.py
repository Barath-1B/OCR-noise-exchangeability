"""Text-level OCR error generators: G1 uniform, G2 distribution-informed.

Step 2 of the matched-error simulator study (`final/05_BUILD_PLAN.md`). G1 is the
practice the paper tests -- i.i.d. character corruption, the standard stand-in for
real OCR error. G2 is parameterised by the profile `scripts/analyze_error_structure.py`
fits on real OCR output, and corrupts in *runs* rather than at isolated positions.

Neither generator targets a CER. Both take a `damage_rate`: the fraction of reference
positions that a replace or a delete consumes, which is exactly the quantity step 1
measures. CER is a different number -- insertions add edits without consuming a
reference position -- and hitting a target CER is step 3's calibration search, not a
parameter here. Measured: naive targeting of 55.5% CER achieves 41.2%, so a generator
that claimed to hit a CER directly would be lying.

Why not extend `src/injection/uniform_injector.py`. It seeds the module-global RNG
inside `inject()`, which is a recorded reproducibility hazard -- it perturbs every
other consumer of `random` in the process. It is also substitution-only, so it cannot
express an operation mix at all, and it reports `actual_cer` as a ratio it assumed
rather than one it measured. Every generator here takes an explicit `random.Random`
and is verified against step 1's analyzer rather than against its own arithmetic.

Replacement and inserted characters are drawn from the alphabet of the text being
corrupted, with the space excluded. A hand-written confusion table would be a second
uncontrolled variable, and `normalize_text` collapses whitespace, so an inserted
space is partly invisible to the very measurement that scores the output. Deletions
still land on real spaces and merge tokens, so token-merging remains represented.

Insertions are placed uniformly even in G2. Step 1 defines runs over replace and
delete positions only -- an insert consumes no reference character -- so clustering
insertions would not change the distribution G2 is asked to reproduce.
"""
from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

#: The three edit operations, in the order they are reported everywhere in this study.
OPERATIONS = ("replace", "delete", "insert")

#: Used only when the text is too degenerate to supply its own alphabet.
FALLBACK_ALPHABET = string.ascii_lowercase + string.digits

#: A substitution-dominant operation mix, standing for the common practice the paper
#: tests. Provenance: the measured mix of a rate-matched uniform simulator recorded in
#: `final/04_EVIDENCE.md` section 6 -- replace 77.9%, delete 10.8%, insert 11.3%.
#:
#: What this is NOT. It is not a reproduction of any particular published generator.
#: The papers this study motivates itself against (Hamdi 2020, Boros 2020, Xu 2021,
#: Gupte 2021, Hegghammer 2021) do not share one injector, and several do not publish
#: their operation mix at all. The defensible claim is narrow: this mix is
#: substitution-dominant, as those injectors are, and it is measured rather than
#: invented. Whether it faithfully represents a specific paper is a separate check
#: that has not been done, and no result here should be read as testing one.
NAIVE_MIX = {"replace": 0.779, "delete": 0.108, "insert": 0.113}

#: Damage placement strategies, and the operation mixes crossed with them. Arm names
#: are "<placement>-<mix>" so the 2x2 ablation has one identity scheme end to end.
PLACEMENTS = ("uniform", "clustered")
MIXES = ("fitted", "naive")


@dataclass(frozen=True)
class ErrorProfile:
    """An operation mix, and optionally a run-length distribution.

    `run_lengths` maps a run length to a weight. It is None for a generator that
    places damage at isolated positions.
    """

    operation_mix: Mapping[str, float]
    run_lengths: Mapping[int, float] | None = None

    def __post_init__(self) -> None:
        missing = [op for op in OPERATIONS if op not in self.operation_mix]
        if missing:
            raise ValueError(f"operation_mix is missing {missing}")
        total = sum(self.operation_mix[op] for op in OPERATIONS)
        if total <= 0:
            raise ValueError("operation_mix sums to zero")
        if self.operation_mix["replace"] + self.operation_mix["delete"] <= 0:
            raise ValueError(
                "operation_mix is all insertions; no reference position would be damaged"
            )
        if self.run_lengths is not None:
            if not self.run_lengths:
                raise ValueError("run_lengths is empty")
            if any(length < 1 for length in self.run_lengths):
                raise ValueError("run lengths must be at least 1")
            if sum(self.run_lengths.values()) <= 0:
                raise ValueError("run_lengths weights sum to zero")

    @property
    def normalized_mix(self) -> dict[str, float]:
        total = sum(self.operation_mix[op] for op in OPERATIONS)
        return {op: self.operation_mix[op] / total for op in OPERATIONS}

    @classmethod
    def from_summary(cls, path: Path, split: str = "train") -> "ErrorProfile":
        """Load the profile step 1 fitted, from `results/error_structure/summary.json`.

        `split` defaults to "train" on purpose. Step 4 evaluates on held-out
        contributors, and fitting the generator on the corpus would leak those
        documents into a profile that is then scored against them.
        """
        summary = json.loads(Path(path).read_text(encoding="utf-8"))
        if split not in summary:
            raise KeyError(f"{split!r} not in {path}; have {sorted(summary)}")
        block = summary[split]
        return cls(
            operation_mix=dict(block["operation_mix"]),
            run_lengths={
                int(length): float(count)
                for length, count in block["runs"]["histogram"].items()
            },
        )


def _alphabet_of(text: str) -> Sequence[str]:
    alphabet = sorted(set(text) - {" "})
    return alphabet if len(alphabet) >= 2 else list(FALLBACK_ALPHABET)


def _split_damage(count: int, mix: Mapping[str, float], rng: random.Random) -> list[str]:
    """Assign `count` damaged positions to replace or delete in the mix's proportion.

    Insertions are handled separately because they consume no reference position.
    """
    weights = [mix["replace"], mix["delete"]]
    if sum(weights) <= 0:  # pragma: no cover - rejected by ErrorProfile
        raise ValueError("mix has no replace or delete mass")
    return rng.choices(["replace", "delete"], weights=weights, k=count) if count else []


def _insert_count(damaged: int, mix: Mapping[str, float]) -> int:
    """Insertions implied by the mix, given how many positions are damaged.

    The mix is a proportion over all three operations, so the insert count that
    reproduces it is damaged * p_insert / (p_replace + p_delete).
    """
    consuming = mix["replace"] + mix["delete"]
    return int(round(damaged * mix["insert"] / consuming)) if consuming > 0 else 0


def _apply(
    text: str,
    operations: Mapping[int, str],
    insert_positions: Sequence[int],
    rng: random.Random,
) -> str:
    """Rebuild the text with the chosen operations applied."""
    alphabet = _alphabet_of(text)
    inserts: dict[int, int] = {}
    for position in insert_positions:
        inserts[position] = inserts.get(position, 0) + 1

    out: list[str] = []
    for index, char in enumerate(text):
        for _ in range(inserts.get(index, 0)):
            out.append(rng.choice(alphabet))
        operation = operations.get(index)
        if operation == "delete":
            continue
        if operation == "replace":
            choices = [c for c in alphabet if c != char] or list(FALLBACK_ALPHABET)
            out.append(rng.choice(choices))
        else:
            out.append(char)
    for _ in range(inserts.get(len(text), 0)):
        out.append(rng.choice(alphabet))
    return "".join(out)


class UniformGenerator:
    """G1. Every reference position is damaged independently with equal probability.

    This is the common practice the study tests: damage spread evenly over the text,
    so runs longer than one character occur only by coincidence.
    """

    name = "uniform"

    def __init__(self, profile: ErrorProfile):
        self.profile = profile

    def corrupt(self, text: str, damage_rate: float, rng: random.Random) -> str:
        if not text or damage_rate <= 0:
            return text
        mix = self.profile.normalized_mix
        count = min(len(text), int(round(damage_rate * len(text))))
        if count <= 0:
            return text
        positions = rng.sample(range(len(text)), count)
        operations = dict(zip(positions, _split_damage(count, mix, rng)))
        inserts = [rng.randrange(len(text) + 1) for _ in range(_insert_count(count, mix))]
        return _apply(text, operations, inserts, rng)


class ClusteredGenerator:
    """G2. Damage is placed in runs drawn from a fitted run-length distribution.

    Runs are kept separated by at least one intact character, because two adjacent
    runs are one longer run and would silently distort the distribution the
    generator was asked to reproduce.
    """

    name = "clustered"

    def __init__(self, profile: ErrorProfile):
        if profile.run_lengths is None:
            raise ValueError("ClusteredGenerator requires a run-length distribution")
        self.profile = profile
        self._lengths = sorted(profile.run_lengths)
        self._weights = [profile.run_lengths[length] for length in self._lengths]

    def _draw_runs(self, budget: int, rng: random.Random) -> list[int]:
        """Run lengths summing to at most `budget`, drawn from the distribution."""
        runs: list[int] = []
        total = 0
        while total < budget:
            length = rng.choices(self._lengths, weights=self._weights, k=1)[0]
            length = min(length, budget - total)
            if length <= 0:
                break
            runs.append(length)
            total += length
        return runs

    def corrupt(self, text: str, damage_rate: float, rng: random.Random) -> str:
        if not text or damage_rate <= 0:
            return text
        mix = self.profile.normalized_mix
        budget = min(len(text), int(round(damage_rate * len(text))))
        if budget <= 0:
            return text

        runs = self._draw_runs(budget, rng)
        # Separating k runs costs k-1 intact characters. If the text cannot afford
        # that, drop runs rather than let them merge -- merging would report a
        # different distribution than the one requested.
        while runs and (len(text) - sum(runs)) < (len(runs) - 1):
            runs.pop()
        if not runs:
            return text

        damaged = sum(runs)
        # Distribute the intact characters into the gaps around the runs: one
        # mandatory separator between neighbours, the remainder placed at random.
        # O(free) and obviously correct, which beats a clever composition sampler
        # at these sizes (documents are hundreds of characters).
        free = len(text) - damaged - (len(runs) - 1)
        gaps = [0] * (len(runs) + 1)
        for _ in range(free):
            gaps[rng.randrange(len(gaps))] += 1

        operations: dict[int, str] = {}
        assignments = _split_damage(damaged, mix, rng)
        cursor = 0
        assigned = 0
        for index, length in enumerate(runs):
            cursor += gaps[index]
            if index > 0:
                cursor += 1  # the mandatory separator
            for offset in range(length):
                operations[cursor + offset] = assignments[assigned]
                assigned += 1
            cursor += length

        inserts = [rng.randrange(len(text) + 1) for _ in range(_insert_count(damaged, mix))]
        return _apply(text, operations, inserts, rng)


def build_generator(name: str, profile: ErrorProfile):
    """Factory over exactly the two placement strategies the study defines."""
    if name == UniformGenerator.name:
        return UniformGenerator(profile)
    if name == ClusteredGenerator.name:
        return ClusteredGenerator(profile)
    raise ValueError(f"unknown generator {name!r}; expected 'uniform' or 'clustered'")


def arm_names() -> tuple[str, ...]:
    """The four ablation arms, in a fixed order."""
    return tuple(f"{placement}-{mix}" for mix in MIXES for placement in PLACEMENTS)


def build_arm(arm: str, fitted: ErrorProfile):
    """Build one ablation arm from its "<placement>-<mix>" name.

    The fitted profile supplies the run-length distribution to BOTH mixes. Clustering
    is a property of where damage lands, not of which operations it uses, so holding
    the run-length distribution fixed while swapping the mix is what makes the 2x2 a
    clean crossing of placement against operation mix.
    """
    placement, _, mix = arm.partition("-")
    if placement not in PLACEMENTS or mix not in MIXES:
        raise ValueError(
            f"unknown arm {arm!r}; expected one of {arm_names()}"
        )
    operation_mix = fitted.operation_mix if mix == "fitted" else NAIVE_MIX
    profile = ErrorProfile(operation_mix=operation_mix, run_lengths=fitted.run_lengths)
    return build_generator(placement, profile)
