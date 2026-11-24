"""Experiment 9's guard rail: the test well may be described, never fitted (GE-0035).

The run itself needs the 4.8 GB archive that is not in the repository, so what
is pinned here is the distinction the whole experiment rests on. GE-0036 will
tune the generator against the ranked differences this run produces. If a 16A
test block could reach that table, the generator - and therefore every model
trained on it - would be fitted to the test well, with the leakage sitting in a
YAML file rather than in a training command, where no one would look for it.

The rest cover the rank correlation, which is the step that turns "these
images differ" into "this difference predicts what the network does", and the
write-up, which is reached only after every block has been measured.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import pytest
from dipnet.eval.domain import StripStats

experiment = importlib.import_module("09_domain_gap")

FINE_TUNE_GRADIENT = 0.80
TEST_GRADIENT = 999.0
"""Deliberately absurd, so a target computed from it would be unmistakable."""

SYNTHETIC_GRADIENT = 0.20
PAIR = 2


def stats(gradient: float) -> StripStats:
    """One strip's statistics, with everything keyed off a single number."""
    return StripStats(
        live_fraction=0.51,
        gradient={50.0: gradient, 90.0: gradient * 2.0},
        contrast={4: gradient, 8: gradient / 2.0},
        run_length_mean=gradient * 10.0,
        column_gain_std=gradient / 4.0,
        depth_spectrum_slope=-gradient,
    )


def sample(population: str, gradient: float, *, firing: float | None = None) -> Any:  # noqa: ANN401
    response = (
        experiment.Response(
            on_feature_share=firing,
            class_shares={
                "bed_boundary": 0.0,
                "conductive_fracture": 1.0,
                "resistive_fracture": 0.0,
                "induced_fracture": 0.0,
            },
        )
        if firing is not None
        else None
    )
    return experiment.Sample(population=population, stats=stats(gradient), response=response)


def population(name: str, gradient: float, *, n: int = 4) -> list[Any]:
    return [sample(name, gradient + index * 0.01) for index in range(n)]


class TestTheTestWellIsNeverFitted:
    def test_a_target_ignores_the_test_blocks_entirely(self) -> None:
        # The absurd test-block value must leave no trace in the table.
        samples = (
            population("real-fine-tune", FINE_TUNE_GRADIENT)
            + population("real-test", TEST_GRADIENT)
            + population("synthetic", SYNTHETIC_GRADIENT)
        )
        ranked = experiment.targets(samples)

        assert ranked
        for difference in ranked:
            assert difference.real < TEST_GRADIENT
        by_name = {difference.name: difference for difference in ranked}
        assert by_name["gradient p50"].real == pytest.approx(FINE_TUNE_GRADIENT + 0.015)

    def test_the_fittable_populations_do_not_include_a_test_one(self) -> None:
        assert all("test" not in name for name in experiment.FITTABLE)

    def test_without_a_fittable_population_there_is_no_target(self) -> None:
        # Describing the test well and generating strips is not enough to tune
        # anything, and the run must produce nothing rather than fall back.
        samples = population("real-test", TEST_GRADIENT) + population(
            "synthetic", SYNTHETIC_GRADIENT
        )
        assert experiment.targets(samples) == []

    def test_without_synthetic_strips_there_is_no_target(self) -> None:
        assert experiment.targets(population("real-fine-tune", FINE_TUNE_GRADIENT)) == []


class TestTheRankedTable:
    def test_differences_are_ordered_by_size(self) -> None:
        samples = population("real-fine-tune", FINE_TUNE_GRADIENT) + population(
            "synthetic", SYNTHETIC_GRADIENT
        )
        ranked = experiment.targets(samples)
        sizes = [abs(difference.standardised) for difference in ranked]
        assert sizes == sorted(sizes, reverse=True)

    def test_every_statistic_names_a_knob(self) -> None:
        # The table exists to hand GE-0036 somewhere to start; a row with no
        # setting behind it is an observation rather than an instruction.
        samples = population("real-fine-tune", FINE_TUNE_GRADIENT) + population(
            "synthetic", SYNTHETIC_GRADIENT
        )
        for difference in experiment.targets(samples):
            assert difference.knob
            assert difference.knob != "unknown"

    def test_a_population_with_no_spread_cannot_be_standardised(self) -> None:
        # Every real block identical means the spread is float noise rather
        # than zero - np.nanstd of three identical 0.8s is 1.1e-16 - so a naive
        # `spread > 0` guard lets it through and the row reports a difference
        # of order 1e15. Finite, top of the ranked table, and pointing GE-0036
        # at rounding error. `live fraction` over one well is nearly this case.
        samples = [sample("real-fine-tune", FINE_TUNE_GRADIENT) for _ in range(3)] + population(
            "synthetic", SYNTHETIC_GRADIENT
        )
        assert all(
            math.isnan(difference.standardised) for difference in experiment.targets(samples)
        )


class TestRankCorrelation:
    def test_a_monotone_relationship_is_one(self) -> None:
        assert experiment.spearman([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) == pytest.approx(
            1.0
        )

    def test_a_reversed_one_is_minus_one(self) -> None:
        assert experiment.spearman([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]) == pytest.approx(
            -1.0
        )

    def test_it_is_rank_based_rather_than_linear(self) -> None:
        # One extreme block must not be able to carry the relationship, which
        # is the whole reason this is Spearman.
        assert experiment.spearman([1.0, 2.0, 3.0, 1e9], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)

    def test_too_few_points_is_not_a_correlation(self) -> None:
        assert math.isnan(experiment.spearman([1.0, 2.0], [1.0, 2.0]))

    def test_a_constant_series_has_no_correlation(self) -> None:
        assert math.isnan(experiment.spearman([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]))

    def test_values_that_are_not_numbers_are_dropped_in_pairs(self) -> None:
        with_nan = experiment.spearman([1.0, math.nan, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        assert with_nan == pytest.approx(1.0)


class TestTheWriteUpRenders:
    """Reached only after every block has been measured, so it is cheapest to test here."""

    def samples(self, *, with_response: bool) -> list[Any]:
        firing = [0.10, 0.12, 0.14, 0.16]
        fine_tune = [
            sample(
                "real-fine-tune",
                FINE_TUNE_GRADIENT + index * 0.01,
                firing=f if with_response else None,
            )
            for index, f in enumerate(firing)
        ]
        return fine_tune + population("synthetic", SYNTHETIC_GRADIENT)

    def test_it_renders_with_a_checkpoint(self) -> None:
        samples = self.samples(with_response=True)
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "What a real FMI strip has" in body
        assert "never an input to it" in body

    def test_it_renders_without_one(self) -> None:
        # A legitimate run: measuring the images needs no network.
        samples = self.samples(with_response=False)
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "No checkpoint was given" in body

    def test_it_says_so_when_the_second_well_is_absent(self) -> None:
        samples = self.samples(with_response=True)
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "58-32 is not downloaded" in body

    def test_a_weak_link_is_reported_as_weak(self) -> None:
        # The outcome that argues for GE-0020 over GE-0036, so it must not be
        # phrased as an instruction to go and change a knob.
        samples = [
            sample("real-fine-tune", FINE_TUNE_GRADIENT + index * 0.01, firing=firing)
            for index, firing in enumerate([0.10, 0.30, 0.11, 0.29])
        ] + population("synthetic", SYNTHETIC_GRADIENT)
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "that is weak" in body or "No statistic could be correlated" in body
