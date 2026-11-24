"""Tests for the generator's type-accuracy ceiling (GE-0041).

The claim under test is that a ceiling exists at all: that part of the gap
between a reported type accuracy and 1.0 belongs to `configs/synth.yaml` and
not to the network. The committed generator draws `bed_boundary` and
`conductive_fracture` with identical pixel distributions, so the first test
below is the one that matters - a class drawn that way is unlearnable however
long anyone trains.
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

    def test_bed_boundary_is_unlearnable(self) -> None:
        # Drawn with the same polarity, thickness, contrast, visibility and dip
        # range as `conductive_fracture`, which has a larger prior. No
        # classifier recovers any of it.
        measured = ceiling(config())
        assert measured.recall["bed_boundary"] == pytest.approx(0.0)
        assert "bed_boundary" in measured.unlearnable()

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
        # The proposed fix in one of its two forms: stop drawing a class that
        # cannot be told apart from another.
        before = ceiling(config()).accuracy
        after = ceiling(
            weighted(conductive_fracture=0.5, resistive_fracture=0.25, induced_fracture=0.1)
        ).accuracy
        assert after > before

    def test_a_larger_share_of_the_unlearnable_class_lowers_it(self) -> None:
        worse = ceiling(
            weighted(
                bed_boundary=0.45,
                conductive_fracture=0.5,
                resistive_fracture=0.25,
                induced_fracture=0.1,
            )
        ).accuracy
        assert worse < ceiling(config()).accuracy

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
