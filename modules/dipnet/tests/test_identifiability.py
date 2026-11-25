"""Tests for the generator's type-accuracy ceiling (GE-0041).

The claim under test is that a ceiling exists at all: that part of the gap
between a reported type accuracy and 1.0 belongs to `configs/synth.yaml` and
not to the network.

**What changed in GE-0036.** When GE-0041 wrote these tests, the committed
generator drew `bed_boundary` and `conductive_fracture` with identical pixel
distributions, and the ceiling was 0.771 with that class at 0.000 achievable
recall. `features.class_thickness_m` now draws beds at 0.05-0.4 m against
every fracture's 0.002-0.02 m, so the class is identifiable from its own
pixels and the ceiling is 0.901.

The invariant worth protecting is **not** that the committed generator is
broken - it is that a class drawn like another is unlearnable *and the ceiling
detects it*. So GE-0041's measurement is kept below as a regression test on a
config built without the override, which is what the generator used to be.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import cast

import pytest
from dipnet.synth import SynthConfig
from dipnet.synth.identifiability import Ceiling, ceiling
from ge_contract import FeatureType

PERFECT = 1.0
HALF = 0.5


def config() -> SynthConfig:
    return SynthConfig.from_yaml()


def without_class_ranges() -> SynthConfig:
    """The generator as it was before GE-0036: every class drawn alike.

    What GE-0041 measured. Kept so the mechanism stays under test without
    relying on the committed file carrying the defect.
    """
    base = config()
    return dataclasses.replace(
        base,
        features=dataclasses.replace(base.features, class_thickness_m={}, class_contrast={}),
    )


def weighted(**weights: float) -> SynthConfig:
    """The committed config with different class weights."""
    base = config()
    mapping: Mapping[FeatureType, float] = cast("Mapping[FeatureType, float]", dict(weights))
    return dataclasses.replace(
        base, features=dataclasses.replace(base.features, class_weights=mapping)
    )


class TestTheCommittedGeneratorHasACeiling:
    def test_it_is_below_one(self) -> None:
        # If this ever passes trivially, the generator has been fixed and the
        # rest of this module is about history.
        assert ceiling(config()).accuracy < PERFECT

    def test_bed_boundary_is_now_recoverable(self) -> None:
        # GE-0036 gave it bed-like thickness, which overlaps no fracture's, so
        # it is identifiable from its own pixels. This is the assertion that
        # replaced GE-0041's measurement of the same class at 0.000.
        measured = ceiling(config())
        assert measured.recall["bed_boundary"] == pytest.approx(PERFECT)
        assert "bed_boundary" not in measured.unlearnable()

    def test_a_class_drawn_like_another_is_still_unlearnable(self) -> None:
        # GE-0041's finding, kept as a regression test on the mechanism rather
        # than on the committed file: strip the per-class ranges and the class
        # becomes unrecoverable again, exactly as measured then.
        measured = ceiling(without_class_ranges())
        assert measured.recall["bed_boundary"] == pytest.approx(0.0)
        assert "bed_boundary" in measured.unlearnable()

    def test_the_ceiling_it_used_to_have_is_still_reproducible(self) -> None:
        # 0.771, the number GE-0041 published and GE-0034 was told to quote
        # against. A reader checking that row must be able to get it back.
        assert ceiling(without_class_ranges()).accuracy == pytest.approx(0.771, abs=0.001)

    def test_resistive_is_fully_recoverable(self) -> None:
        # It is the one class with its own polarity, so it is the control: if
        # this were below one, the computation would be wrong rather than the
        # generator.
        assert ceiling(config()).recall["resistive_fracture"] == pytest.approx(PERFECT)

    def test_induced_is_partly_recoverable(self) -> None:
        # Its artefact path puts it above the ordinary dip range, which is
        # identifiable; the copies drawn through `class_weights` are not.
        recall = ceiling(config()).recall["induced_fracture"]
        assert 0.0 < recall < PERFECT

    def test_the_shares_are_a_distribution(self) -> None:
        assert sum(ceiling(config()).share.values()) == pytest.approx(1.0)

    def test_loss_and_accuracy_agree(self) -> None:
        measured = ceiling(config())
        assert measured.accuracy + measured.loss == pytest.approx(1.0)


class TestWhatTheCeilingRespondsTo:
    """The ceiling has to move for the right reasons, or it measures nothing."""

    def test_dropping_the_confusable_class_raises_it(self) -> None:
        # One of the two fixes GE-0041 offered: stop drawing a class that
        # cannot be told apart from another. Measured against the generator
        # that still has the confusion, since the committed one no longer does.
        confused = without_class_ranges()
        before = ceiling(confused).accuracy
        after = ceiling(
            dataclasses.replace(
                confused,
                features=dataclasses.replace(
                    confused.features,
                    class_weights={
                        "conductive_fracture": 0.5,
                        "resistive_fracture": 0.25,
                        "induced_fracture": 0.1,
                    },
                ),
            )
        ).accuracy
        assert after > before

    def test_a_larger_share_of_an_unlearnable_class_lowers_it(self) -> None:
        confused = without_class_ranges()
        worse = ceiling(
            dataclasses.replace(
                confused,
                features=dataclasses.replace(
                    confused.features,
                    class_weights={
                        "bed_boundary": 0.45,
                        "conductive_fracture": 0.5,
                        "resistive_fracture": 0.25,
                        "induced_fracture": 0.1,
                    },
                ),
            )
        ).accuracy
        assert worse < ceiling(confused).accuracy

    def test_a_larger_share_of_a_separable_class_raises_it(self) -> None:
        # The other direction, and the one GE-0036 created: now that beds are
        # drawn as beds, more of them is more of a class that is perfectly
        # recoverable.
        assert (
            ceiling(
                weighted(
                    bed_boundary=0.45,
                    conductive_fracture=0.5,
                    resistive_fracture=0.25,
                    induced_fracture=0.1,
                )
            ).accuracy
            > ceiling(config()).accuracy
        )

    def test_giving_a_class_its_own_thickness_is_what_raised_the_ceiling(self) -> None:
        # The GE-0036 fix, isolated: the only difference between these two
        # configs is `class_thickness_m`.
        assert ceiling(config()).accuracy > ceiling(without_class_ranges()).accuracy

    def test_a_generator_drawing_only_separable_classes_has_no_ceiling(self) -> None:
        # Resistive is separable by polarity and induced by its artefact path,
        # so a generator drawing only those two should be fully learnable.
        base = config()
        only_separable = dataclasses.replace(
            base,
            features=dataclasses.replace(base.features, class_weights={"resistive_fracture": 1.0}),
        )
        assert ceiling(only_separable).accuracy == pytest.approx(PERFECT)


class TestItRefusesNonsense:
    def test_a_generator_that_draws_nothing_has_no_ceiling(self) -> None:
        base = config()
        empty = dataclasses.replace(
            base,
            features=dataclasses.replace(base.features, count=(0, 0)),
            artefacts=dataclasses.replace(
                base.artefacts,
                induced_fractures=dataclasses.replace(
                    base.artefacts.induced_fractures, enabled=False, count=(0, 0)
                ),
            ),
        )
        with pytest.raises(ValueError, match="draws no features"):
            ceiling(empty)

    def test_the_result_is_a_ceiling_object(self) -> None:
        assert isinstance(ceiling(config()), Ceiling)
