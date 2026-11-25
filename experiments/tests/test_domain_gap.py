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

import dataclasses
import importlib
import math
from typing import Any

import pytest
from dipnet.eval.domain import StripStats
from dipnet.synth import SynthConfig

experiment = importlib.import_module("09_domain_gap")

FINE_TUNE_GRADIENT = 0.80
TEST_GRADIENT = 999.0
"""Deliberately absurd, so a target computed from it would be unmistakable."""

SYNTHETIC_GRADIENT = 0.20
REAL_BLOCKS = 3
"""Real blocks in the mixed fixture, named so the assertion is not a bare literal."""
PAIR = 2


def stats(gradient: float, *, live_fraction: float = 0.51) -> StripStats:
    """One strip's statistics, with everything keyed off a single number."""
    return StripStats(
        live_fraction=live_fraction,
        gradient={50.0: gradient, 90.0: gradient * 2.0},
        contrast={4: gradient, 8: gradient / 2.0},
        run_length_mean=gradient * 10.0,
        column_gain_std=gradient / 4.0,
        depth_spectrum_slope=-gradient,
    )


def response(firing: float, *, threshold: float, dominant: str) -> Any:  # noqa: ANN401
    shares = dict.fromkeys(
        ("bed_boundary", "conductive_fracture", "resistive_fracture", "induced_fracture"), 0.0
    )
    shares[dominant] = 1.0
    return experiment.Response(threshold=threshold, on_feature_share=firing, class_shares=shares)


def sample(
    population: str,
    gradient: float,
    *,
    firing: float | None = None,
    real_dominant: str | None = None,
) -> Any:  # noqa: ANN401
    responses: dict[str, Any] = {}
    if firing is not None:
        responses[experiment.STORED] = response(
            firing, threshold=0.93, dominant="conductive_fracture"
        )
        if real_dominant is not None:
            responses[experiment.REAL] = response(firing, threshold=0.9995, dominant=real_dominant)
    return experiment.Sample(population=population, stats=stats(gradient), responses=responses)


def population_samples() -> list[Any]:
    return population("synthetic", SYNTHETIC_GRADIENT)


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


class TestTheControlCannotBecomeTheConclusion:
    """The failure this guards actually happened on the first real run.

    `live fraction` is the control: pad coverage is 51% real against 55%
    generated, known since GE-0008 and deliberately not a thing to tune. But
    every block of one well has nearly the same coverage, so its within-real
    spread is tiny, and standardising a small difference by a tiny spread put
    it at the top of the ranked table at -5.16 - above every real target. The
    write-up duly instructed the next ticket to go and change
    `pad_gaps.pad_coverage`, which is the one row in the table that must never
    be an instruction.
    """

    @staticmethod
    def ranked(control_size: float, target_size: float) -> list[Any]:
        return [
            experiment.Difference(
                name="live fraction",
                real=0.509,
                synthetic=0.545,
                spread=abs(0.509 - 0.545) / control_size,
                knob="artefacts.pad_gaps.pad_coverage (the control)",
            ),
            experiment.Difference(
                name="contrast 8px",
                real=0.448,
                synthetic=0.276,
                spread=abs(0.448 - 0.276) / target_size,
                knob="background.fractal_amplitude",
            ),
        ]

    def test_the_control_is_named_as_one(self) -> None:
        control, target = self.ranked(5.16, 2.61)
        assert control.is_control
        assert not target.is_control

    def test_a_control_that_outranks_everything_is_not_the_instruction(self) -> None:
        body = experiment._headline(self.ranked(5.16, 2.61))
        assert "contrast 8px" in body
        assert "`background.fractal_amplitude` is where GE-0036 should start" in body
        assert "pad_coverage (the control)` is where GE-0036 should start" not in body

    def test_and_the_write_up_explains_why_it_outranked_them(self) -> None:
        body = experiment._headline(self.ranked(5.16, 2.61))
        assert "The control outranks it" in body
        assert "tiny spread" in body

    def test_a_control_that_does_not_outrank_needs_no_caveat(self) -> None:
        body = experiment._headline(self.ranked(0.5, 2.61))
        assert "contrast 8px" in body
        assert "The control outranks it" not in body

    def test_the_table_marks_the_control_row(self) -> None:
        table = experiment.difference_table(self.ranked(5.16, 2.61))
        assert "live fraction *(control)*" in table
        assert "contrast 8px *(control)*" not in table


class TestTheTwoCutsAreNotJoined:
    """GE-0033 measured the collapse at one threshold; this run describes another.

    They differ by a factor of sixteen in mask density, so the write-up must
    report both rather than call one "the same collapse" the other found - and
    when the dominant class *changes* between them, that is a finding in itself:
    it means the class is a property of the operating point, not of the model.
    """

    @staticmethod
    def samples(*, real_dominant: str) -> list[Any]:
        return [
            sample(
                "real-fine-tune",
                FINE_TUNE_GRADIENT + index * 0.01,
                firing=0.10 + index * 0.02,
                real_dominant=real_dominant,
            )
            for index in range(4)
        ] + population("synthetic", SYNTHETIC_GRADIENT)

    def test_a_class_that_changes_with_the_cut_is_reported_as_the_finding(self) -> None:
        body = experiment.note(
            self.samples(real_dominant="resistive_fracture"),
            experiment.targets(self.samples(real_dominant="resistive_fracture")),
            checkpoint=None,
        )
        assert "decided by where the mask is cut" in body
        assert "not stable even within one checkpoint" in body
        assert "reporting the cut and the blocks" in body

    def test_a_class_that_survives_the_cut_is_reported_as_agreement(self) -> None:
        body = experiment.note(
            self.samples(real_dominant="conductive_fracture"),
            experiment.targets(self.samples(real_dominant="conductive_fracture")),
            checkpoint=None,
        )
        assert "the class survives the cut" in body
        assert "at both cuts" in body
        assert "decided by where the mask is cut" not in body

    def test_both_cuts_appear_in_the_table_with_their_thresholds(self) -> None:
        table = experiment.response_table(self.samples(real_dominant="resistive_fracture"))
        assert "| synthetic | 0.93 |" in table
        assert "| real | 0.9995 |" in table

    def test_the_contrast_family_is_flagged_as_one_statistic(self) -> None:
        samples = self.samples(real_dominant="resistive_fracture")
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "one statistic at three scales, not three findings" in body


class TestTheTwoRoutesToARecommendation:
    """Largest-difference and readable-mechanism are independent arguments.

    Agreeing on a setting is the strongest evidence this run can produce, and
    disagreeing is a warning rather than a detail - so both are stated, and
    both are tested.
    """

    @staticmethod
    def ranked(mechanism_knob: str) -> list[Any]:
        return [
            experiment.Difference(
                name="contrast 8px",
                real=0.448,
                synthetic=0.276,
                spread=(0.448 - 0.276) / 2.61,
                knob="background.fractal_amplitude",
            ),
            experiment.Difference(
                name="gradient p50",
                real=0.089,
                synthetic=0.021,
                spread=(0.089 - 0.021) / 1.08,
                knob=mechanism_knob,
            ),
            experiment.Difference(
                name="gradient p99",
                real=1.929,
                synthetic=1.941,
                spread=0.5,
                knob="features.contrast",
            ),
        ]

    def test_agreement_is_called_the_strongest_thing_in_the_run(self) -> None:
        body = experiment._convergence(self.ranked("background.fractal_amplitude"))
        assert "Both routes name the same setting" in body
        assert "`background.fractal_amplitude`" in body

    def test_a_shared_setting_is_found_inside_a_list_of_them(self) -> None:
        # Knobs are comma-separated, so the overlap has to be per setting and
        # not a string comparison of the whole field.
        body = experiment._convergence(
            self.ranked("background.fractal_amplitude, features.contrast")
        )
        assert "Both routes name the same setting" in body

    def test_disagreement_is_a_warning_rather_than_silence(self) -> None:
        body = experiment._convergence(self.ranked("artefacts.button_noise.sigma"))
        assert "The two routes disagree about the setting" in body
        assert "change one at a time" in body

    def test_the_mechanism_derives_its_ratio_from_the_rows_it_reads(self) -> None:
        body = experiment._mechanism(self.ranked("background.fractal_amplitude"))
        # 0.089 / 0.021 = 4.238..., and |1.929 - 1.941| / 1.929 = 0.6%.
        assert "4.2 times" in body
        assert "within 1%" in body


class TestTheFittedPopulationBeingTheOutlier:
    """If the interval everything is fitted on is the odd one out, say so.

    `configs/splits.yaml` reserves the fine-tune block for adaptation, so it is
    where GE-0033 chose the real-domain threshold and where GE-0036 and GE-0020
    will fit. A class behaviour peculiar to that interval is inherited by every
    value chosen there, and the warning only makes sense when it is *that*
    population flipping rather than the other.
    """

    @staticmethod
    def samples(*, fine_tune_flips: bool, test_flips: bool) -> list[Any]:
        rows = []
        for population, flips in (("real-fine-tune", fine_tune_flips), ("real-test", test_flips)):
            rows += [
                sample(
                    population,
                    FINE_TUNE_GRADIENT + index * 0.01,
                    firing=0.10 + index * 0.02,
                    real_dominant="resistive_fracture" if flips else "conductive_fracture",
                )
                for index in range(3)
            ]
        return rows + population_samples()

    def test_the_warning_fires_when_only_the_fitted_block_flips(self) -> None:
        body = experiment._collapse_sentence(self.samples(fine_tune_flips=True, test_flips=False))
        assert "the population that flips is the **fine-tune block**" in body
        assert "outlier of the two intervals" in body

    def test_it_does_not_fire_when_both_flip(self) -> None:
        # Both flipping is a statement about the cut, not about one interval.
        body = experiment._collapse_sentence(self.samples(fine_tune_flips=True, test_flips=True))
        assert "outlier of the two intervals" not in body

    def test_it_does_not_fire_when_the_test_blocks_are_the_odd_ones(self) -> None:
        body = experiment._collapse_sentence(self.samples(fine_tune_flips=False, test_flips=True))
        assert "outlier of the two intervals" not in body


class TestSilenceIsNotAlwaysAFailure:
    """A class the network never predicts is a defect only if the rock has any.

    `LABEL_MAP` maps no published label to `bed_boundary` for either well -
    this is granite and neither expert log holds a single bedding pick - so
    declining to predict it is the type head agreeing with the interpretation.
    An earlier version of this paragraph filed that under the collapse, which
    reported the model's best real-rock behaviour as a symptom.
    """

    @staticmethod
    def samples(silent_class: str) -> list[Any]:
        rows = []
        for index in range(3):
            shares = dict.fromkeys(sorted(experiment.CLASS_INDEX), 0.0)
            for name in shares:
                shares[name] = 0.0 if name == silent_class else 1.0 / 3.0
            rows.append(
                experiment.Sample(
                    population="real-fine-tune",
                    stats=stats(FINE_TUNE_GRADIENT + index * 0.01),
                    responses={
                        experiment.STORED: experiment.Response(
                            threshold=0.93, on_feature_share=0.11, class_shares=shares
                        )
                    },
                )
            )
        return rows

    def test_the_published_classes_come_from_the_label_map(self) -> None:
        published = experiment.published_classes()
        assert "bed_boundary" not in published
        assert {"conductive_fracture", "resistive_fracture", "induced_fracture"} <= published

    @staticmethod
    def synthetic(silent_class: str | None) -> list[Any]:
        """Generated strips where the head does, or does not, predict the class."""
        shares = dict.fromkeys(sorted(experiment.CLASS_INDEX), 0.0)
        for name in shares:
            shares[name] = 0.0 if name == silent_class else 1.0 / 3.0
        return [
            experiment.Sample(
                population="synthetic",
                stats=stats(SYNTHETIC_GRADIENT + index * 0.01),
                responses={
                    experiment.STORED: experiment.Response(
                        threshold=0.93, on_feature_share=0.03, class_shares=shares
                    )
                },
            )
            for index in range(3)
        ]

    @staticmethod
    def drawing_beds() -> Any:  # noqa: ANN401
        """A generator that still draws `bed_boundary`, as this one did before GE-0036.

        Needed because the committed generator draws only published classes
        now, so the two "drawn but absent from the rock" branches cannot be
        reached from it at all.
        """
        base = SynthConfig.from_yaml()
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
            ),
        )

    def test_a_class_absent_from_the_rock_but_drawn_and_found_on_synthetic(self) -> None:
        # The head is responding to the domain: it predicts the class where it
        # exists and declines it where it does not.
        body = experiment._silence_sentence(
            self.samples("bed_boundary") + self.synthetic(None), synth=self.drawing_beds()
        )
        assert "responding to the domain" in body
        assert "right on real rock for a reason" in body

    def test_a_class_the_head_never_predicts_anywhere_is_a_right_answer_for_no_reason(
        self,
    ) -> None:
        # What the real data shows: silent on real AND on synthetic, where the
        # generator draws it. Correct on granite by coincidence.
        # Measured against a generator that draws the class, since the
        # committed one no longer does - a class it never draws is a different
        # case, in the test below.
        body = experiment._silence_sentence(
            self.samples("bed_boundary") + self.synthetic("bed_boundary"),
            synth=self.drawing_beds(),
        )
        assert "not the head recognising granite" in body
        assert "A right answer for no reason" in body
        assert "class weight of 0.15" in body

    def test_a_class_the_generator_does_not_draw_is_not_a_finding(self) -> None:
        # GE-0036 dropped `bed_boundary` from `features.class_weights`. Silence
        # on a class absent from training says nothing about the head, and must
        # not be reported as the generator failing to teach it.
        body = experiment._silence_sentence(
            self.samples("bed_boundary") + self.synthetic("bed_boundary")
        )
        assert "does not draw" in body
        assert "nothing here about the head" in body
        assert "failing to teach" not in body

    def test_a_class_the_rock_does_have_is_reported_as_a_failure(self) -> None:
        body = experiment._silence_sentence(
            self.samples("resistive_fracture") + self.synthetic(None)
        )
        assert "that one is a failure" in body


class TestRealClaimsUseRealSamplesOnly:
    """The network is run over generated strips too, so every "on real rock"
    claim has to say which samples it means or it averages the comparison into
    itself."""

    @staticmethod
    def mixed() -> list[Any]:
        real = [
            sample("real-fine-tune", FINE_TUNE_GRADIENT + i * 0.01, firing=0.10 + i * 0.02)
            for i in range(3)
        ]
        # Synthetic strips whose head puts everything into the class the real
        # blocks never predict, which would flip the finding if pooled.
        loud = dict.fromkeys(sorted(experiment.CLASS_INDEX), 0.0)
        loud["bed_boundary"] = 1.0
        synthetic = [
            experiment.Sample(
                population="synthetic",
                stats=stats(SYNTHETIC_GRADIENT + i * 0.01),
                responses={
                    experiment.STORED: experiment.Response(
                        threshold=0.93, on_feature_share=0.04, class_shares=loud
                    )
                },
            )
            for i in range(3)
        ]
        return real + synthetic

    def test_synthetic_strips_do_not_enter_the_never_predicted_set(self) -> None:
        silent = experiment._never_predicted(self.mixed())
        assert "bed_boundary" in silent

    def test_synthetic_strips_do_not_enter_the_pooled_dominant_class(self) -> None:
        dominant = experiment._dominant(self.mixed(), experiment.STORED)
        assert dominant is not None
        assert dominant[0] == "conductive_fracture"

    def test_synthetic_strips_do_not_enter_the_correlations(self) -> None:
        # Three real blocks is the minimum for a correlation; if the three
        # synthetic ones were pooled in, the sample size would differ and the
        # constant synthetic firing rate would flatten it.
        assert experiment.correlations(self.mixed())
        assert len(experiment.real_only(self.mixed())) == REAL_BLOCKS


class TestTheControlNeverBecomesTheRecommendation:
    """GE-0048: with a second well, the control became the top correlate.

    GE-0035 measured `live fraction` at -0.07 against the firing rate over one
    well and used that to certify the method: a control that correlated
    strongly would mean the per-block relationships were block identity rather
    than texture. Adding 58-32, whose wireline tool covers 66% of the wall
    against 16A's 51%, put the control at the **top** of the correlation table.

    The figure already excluded controls when choosing what to plot. The prose
    did not, so the write-up named `live fraction` as the statistic that
    predicts the firing rate - an instruction to tune `pad_gaps.pad_coverage`,
    which is the one row that must never be one, and a different statistic
    from the one the figure beside it plotted.
    """

    @staticmethod
    def two_wells(*, control_predicts: bool) -> list[Any]:
        """Blocks of two wells whose coverage differs, as the real populations do.

        ``control_predicts`` makes the firing rate track the well rather than
        the texture, which is what a pad-geometry confound looks like.
        """
        rows = [("real-fine-tune", 0.51), ("real-58-32", 0.66)]
        samples = []
        for index, (population, coverage) in enumerate(rows):
            for step in range(4):
                firing = (
                    0.10 + index * 0.05 + step * 0.001 if control_predicts else 0.10 + step * 0.02
                )
                samples.append(
                    experiment.Sample(
                        population=population,
                        stats=stats(0.80 + step * 0.01, live_fraction=coverage),
                        responses={
                            experiment.STORED: response(
                                firing, threshold=0.93, dominant="conductive_fracture"
                            )
                        },
                    )
                )
        return samples

    def test_the_control_can_outrank_every_target(self) -> None:
        # The premise of the rest of this class. If this stops being true the
        # fixture no longer reproduces what two real wells did.
        linked = experiment.correlations(self.two_wells(control_predicts=True))
        control = abs(linked["live fraction"])
        assert control > max(
            abs(value) for name, value in linked.items() if name not in experiment.CONTROLS
        )

    def test_the_write_up_does_not_name_a_control_as_the_predictor(self) -> None:
        body = experiment.note(
            self.two_wells(control_predicts=True) + population_samples(),
            experiment.targets(self.two_wells(control_predicts=True) + population_samples()),
            checkpoint=None,
        )
        assert "strongest link is live fraction" not in body

    def test_it_says_the_control_outranking_weakens_the_null(self) -> None:
        samples = self.two_wells(control_predicts=True) + population_samples()
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "control outranks every target" in body
        assert "not texture" in body

    def test_a_well_behaved_control_certifies_instead(self) -> None:
        samples = self.two_wells(control_predicts=False) + population_samples()
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "control certifies the comparison" in body
        assert "control outranks every target" not in body


class TestTheWriteUpCountsWhatItMeasured:
    def test_the_sample_sentence_counts_every_fittable_block(self) -> None:
        # It used to name the fine-tune blocks alone, which silently became
        # wrong the moment 58-32 joined the fittable population.
        samples = (
            population("real-fine-tune", FINE_TUNE_GRADIENT, n=4)
            + population("real-58-32", 0.9, n=3)
            + population_samples()
        )
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "7 fittable real block(s)" in body

    def test_the_coverage_aside_names_every_real_well(self) -> None:
        # One well quoted as "the real deliverable" reads as a fact about real
        # FMI and is a fact about one tool: 16A is 51%, 58-32 is 66%.
        samples = (
            population("real-fine-tune", FINE_TUNE_GRADIENT)
            + self.with_coverage("real-58-32", 0.66)
            + population_samples()
        )
        body = experiment.note(samples, experiment.targets(samples), checkpoint=None)
        assert "51% on fine-tune" in body
        assert "66% on 58-32" in body
        assert "the real deliverable" not in body

    @staticmethod
    def with_coverage(population_name: str, coverage: float) -> list[Any]:
        return [
            experiment.Sample(
                population=population_name,
                stats=stats(0.9 + index * 0.01, live_fraction=coverage),
                responses={},
            )
            for index in range(4)
        ]
