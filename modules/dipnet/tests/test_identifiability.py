"""Tests for the generator's type-accuracy ceiling (GE-0041).

The claim under test is that a ceiling exists at all: that part of the gap
between a reported type accuracy and 1.0 belongs to `configs/synth.yaml` and
not to the network.

**What changed in GE-0036.** When GE-0041 wrote these tests, the committed
generator drew `bed_boundary` and `conductive_fracture` with identical pixel
distributions, and the ceiling was 0.771 with that class at 0.000 achievable
recall. GE-0041 left two fixes open; GE-0036 measured both and **dropped the
class from what the generator draws**, because drawing beds properly tripled
the generator's own mask density and that density is the diagnostic the whole
sim-to-real program turns on. The committed ceiling is now 0.884 with no
unlearnable class.

The invariant worth protecting is **not** any particular committed value - it
is that a class drawn like another is unlearnable *and the ceiling detects
it*. So GE-0041's generator is rebuilt explicitly below, rather than derived
from the committed config, and its 0.771 stays under test.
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


def ge0041_generator() -> SynthConfig:
    """The generator GE-0041 measured: four classes, every one drawn alike.

    Built explicitly rather than derived from the committed config, which no
    longer draws `bed_boundary` at all. This is the configuration the
    published 0.771 describes, so a reader checking that number can get it
    back.
    """
    base = config()
    return dataclasses.replace(
        base,
        features=dataclasses.replace(
            base.features,
            class_weights={
                "bed_boundary": 0.15,
                "conductive_fracture": 0.5,
                "resistive_fracture": 0.25,
                "induced_fracture": 0.1,
            },
            class_thickness_m={},
            class_contrast={},
        ),
    )


def beds_drawn_as_beds() -> SynthConfig:
    """The fix GE-0036 measured and rejected: beds drawn with bed-like ranges.

    Kept under test because the rejection was on mask density, not on the
    ceiling - the ceiling it reaches is genuinely higher, and the per-class
    machinery that makes it work is still live code.
    """
    base = ge0041_generator()
    return dataclasses.replace(
        base,
        features=dataclasses.replace(
            base.features,
            class_thickness_m={"bed_boundary": (0.05, 0.4)},
            class_contrast={"bed_boundary": (0.05, 0.35)},
        ),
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

    def test_no_class_it_draws_is_unlearnable(self) -> None:
        # The point of the GE-0036 decision: every class the generator draws
        # is one a classifier could in principle recover.
        assert ceiling(config()).unlearnable() == []

    def test_bed_boundary_is_not_drawn_at_all(self) -> None:
        # Dropped rather than drawn: FORGE is granite and neither real well
        # holds a bedding pick, and drawing beds tripled the generator's own
        # mask density, which is the sim-to-real diagnostic.
        assert "bed_boundary" not in config().features.class_weights

    def test_a_class_drawn_like_another_is_unlearnable(self) -> None:
        # GE-0041's finding, kept as a regression test on the mechanism.
        measured = ceiling(ge0041_generator())
        assert measured.recall["bed_boundary"] == pytest.approx(0.0)
        assert "bed_boundary" in measured.unlearnable()

    def test_the_ceiling_ge0041_published_is_still_reproducible(self) -> None:
        # 0.771, the number GE-0041 published and GE-0034 was told to quote
        # against. A reader checking that row must be able to get it back.
        assert ceiling(ge0041_generator()).accuracy == pytest.approx(0.771, abs=0.001)

    def test_dropping_the_class_raises_the_ceiling(self) -> None:
        assert ceiling(config()).accuracy > ceiling(ge0041_generator()).accuracy

    def test_drawing_beds_as_beds_would_raise_it_further(self) -> None:
        # Recorded because it is why the decision needed a second criterion:
        # on the ceiling alone, the rejected option wins.
        assert ceiling(beds_drawn_as_beds()).accuracy > ceiling(config()).accuracy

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
        confused = ge0041_generator()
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
        confused = ge0041_generator()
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

    def test_giving_a_class_its_own_thickness_makes_it_recoverable(self) -> None:
        # The per-class machinery, isolated: the only difference between these
        # two configs is `class_thickness_m`.
        assert ceiling(beds_drawn_as_beds()).recall["bed_boundary"] == pytest.approx(PERFECT)
        assert ceiling(ge0041_generator()).recall["bed_boundary"] == pytest.approx(0.0)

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
