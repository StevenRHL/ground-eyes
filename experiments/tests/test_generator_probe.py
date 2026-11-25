"""Experiment 12's guard rails: the pair it compares, and the rule it applies (GE-0036).

Two things here are worth more than the usual. The probe's whole claim is that
its two members differ in **nothing but the generator**, so the pair itself is
under test rather than assumed - including that the `before` member really is
the configuration every recorded model row in `docs/results.md` describes.

And the decision it reaches commits 2.5 hours of GPU, so the rule is tested
against densities handed to it directly. A rule that is only ever exercised by
the run it decides is a rule nobody has checked.
"""

from __future__ import annotations

import importlib

import pytest
from dipnet.model.train import synth_fingerprint
from dipnet.synth import SynthConfig
from dipnet.synth.fit import FitConfig

experiment = importlib.import_module("12_generator_probe")

BEFORE_FINGERPRINT = "a9f9c01d83fa38a7"
"""The by-eye generator every recorded model row was trained on.

Pinned because it is an identity and not a current value: 07-model-synthetic,
07-fit-and-accuracy and 06-ensemble-test all describe a model trained on this
exact configuration, so if this digest moves, those rows stop having a
generator and the probe stops having a baseline.
"""


def point(threshold: float, before: float, after: float, spread: float) -> experiment.Point:  # type: ignore[name-defined]
    return experiment.Point(threshold=threshold, before=before, after=after, spread=spread)


def flat(difference: float, spread: float, *, n: int = 10) -> tuple[object, ...]:
    """A whole grid moving by the same amount, which is the clean case."""
    return tuple(point(0.9 + 0.01 * index, 0.116, 0.116 - difference, spread) for index in range(n))


class TestThePairDiffersOnlyInTheGenerator:
    def test_the_two_members_are_different_generators(self) -> None:
        before, after = experiment.members()
        assert before.fingerprint != after.fingerprint

    def test_the_before_member_is_the_recorded_baseline(self) -> None:
        before, _ = experiment.members()
        assert before.fingerprint == BEFORE_FINGERPRINT

    def test_the_before_member_carries_ge0041s_class_weights(self) -> None:
        # The generator GE-0041 measured the 0.771 ceiling on: four classes,
        # none of them given its own thickness or contrast.
        before, _ = experiment.members()
        features = before.generator.features
        assert dict(features.class_weights) == experiment.GE0041_WEIGHTS
        assert not features.class_thickness_m
        assert not features.class_contrast

    def test_the_before_member_carries_the_by_eye_texture_knobs(self) -> None:
        # Read from `configs/synthfit.yaml`'s stated baseline, which is what
        # experiment 11 reports its fit against, so "before" means the same
        # thing in both write-ups.
        before, _ = experiment.members()
        baseline = FitConfig.from_yaml().baseline
        assert before.generator.background.fractal_amplitude == pytest.approx(
            baseline["background.fractal_amplitude"]
        )
        assert before.generator.background.fractal_gain == pytest.approx(
            baseline["background.fractal_gain"]
        )
        assert before.generator.artefacts.button_noise.sigma == pytest.approx(
            baseline["artefacts.button_noise.sigma"]
        )

    def test_the_after_member_is_the_committed_generator(self) -> None:
        _, after = experiment.members()
        assert after.fingerprint == synth_fingerprint(SynthConfig.from_yaml())

    def test_the_members_differ_in_nothing_but_the_generator(self) -> None:
        # Everything else about a run comes from one TrainConfig, so the only
        # per-member settings are the generator and where its weights go.
        before, after = experiment.members()
        assert before.checkpoint_name != after.checkpoint_name
        assert "probe" in before.checkpoint_name
        assert "probe" in after.checkpoint_name

    def test_neither_member_overwrites_the_headline_checkpoint(self) -> None:
        # GE-0031 lost the weights behind its recorded rows to exactly this,
        # and GE-0047 exists because of it.
        names = {member.checkpoint_name for member in experiment.members()}
        assert "dipnet-synthetic.pt" not in names
        assert "ge0031-synthetic-seed0.pt" not in names


class TestTheClassMasksAreEqual:
    def test_both_generators_draw_the_same_class_mask_density(self) -> None:
        # The attribution the probe rests on. Dropping `bed_boundary` changed
        # which label a feature carries, not where features are, so a density
        # difference on real rock is the texture and not the labels. If this
        # ever fails, the probe's primary metric stops meaning what it says.
        before, after = experiment.members()
        assert before.own_density == pytest.approx(after.own_density, abs=experiment.SAME_DENSITY)


class TestTheDecisionRule:
    def test_a_clear_move_toward_the_generator_is_a_go(self) -> None:
        # Apart at every threshold, downward, and closing most of the distance
        # from 11.6% to the generator's 3.79%.
        verdict = experiment.decide(flat(0.05, 0.01), target=0.0379)
        assert verdict.outcome == experiment.GO
        assert verdict.retrain

    def test_a_curve_that_does_not_move_is_a_no_go(self) -> None:
        verdict = experiment.decide(flat(0.0005, 0.01), target=0.0379)
        assert verdict.outcome == experiment.NO_GO
        assert not verdict.retrain

    def test_a_move_the_wrong_way_is_a_no_go(self) -> None:
        # The fitted generator marking *more* of the image is not a small go.
        verdict = experiment.decide(flat(-0.05, 0.01), target=0.0379)
        assert verdict.outcome == experiment.NO_GO

    def test_a_reliable_but_immaterial_move_is_not_a_go(self) -> None:
        # Apart at every threshold and in the right direction, but closing
        # 6% of the gap. Reliability without magnitude is a footnote.
        verdict = experiment.decide(flat(0.005, 0.001), target=0.0379)
        assert verdict.outcome == experiment.INCONCLUSIVE
        assert not verdict.retrain

    def test_a_large_move_at_one_threshold_only_is_not_a_go(self) -> None:
        # Magnitude without reliability is noise with a good story.
        points = (
            point(0.99, 0.116, 0.050, 0.01),
            *(point(0.995 + 0.001 * index, 0.116, 0.1155, 0.01) for index in range(9)),
        )
        verdict = experiment.decide(points, target=0.0379)
        assert verdict.outcome == experiment.INCONCLUSIVE

    def test_moving_both_ways_is_never_a_go(self) -> None:
        # Separated in both directions at once: whatever that is, it is not
        # the generator being a lever.
        points = (
            *(point(0.99 + 0.001 * index, 0.116, 0.050, 0.01) for index in range(6)),
            *(point(0.996 + 0.001 * index, 0.116, 0.180, 0.01) for index in range(4)),
        )
        verdict = experiment.decide(points, target=0.0379)
        assert verdict.outcome == experiment.INCONCLUSIVE

    def test_a_difference_inside_the_block_spread_does_not_count(self) -> None:
        # The spread is the block-to-block standard deviation of the paired
        # difference, so a mean difference smaller than it is not a difference.
        assert not point(0.99, 0.116, 0.100, 0.05).separated
        assert point(0.99, 0.116, 0.100, 0.005).separated

    def test_closed_share_is_measured_against_the_generators_own_density(self) -> None:
        # 11.6% to 3.79% is the whole gap; closing half of it lands at 7.7%.
        half = point(0.99, 0.116, 0.116 - 0.5 * (0.116 - 0.0379), 0.001)
        assert half.closed_share(0.0379) == pytest.approx(0.5)

    def test_a_model_already_at_the_target_cannot_close_a_negative_gap(self) -> None:
        # Guard against dividing by a gap that is zero or inverted, which would
        # turn a meaningless comparison into a confident percentage.
        assert point(0.99, 0.0379, 0.0379, 0.001).closed_share(0.0379) == 0.0
        assert point(0.99, 0.02, 0.01, 0.001).closed_share(0.0379) == 0.0


class TestTheWriteUpMatchesTheVerdict:
    def test_each_outcome_writes_its_own_paragraph(self) -> None:
        cases = {
            experiment.GO: flat(0.05, 0.01),
            experiment.NO_GO: flat(0.0005, 0.01),
            experiment.INCONCLUSIVE: flat(0.005, 0.001),
        }
        written = {}
        for outcome, points in cases.items():
            verdict = experiment.decide(points, target=0.0379)
            assert verdict.outcome == outcome
            written[outcome] = experiment.verdict_paragraph(verdict)
            assert f"Verdict: {outcome}" in written[outcome]
        # A go is the only one that spends the GPU, and the only one that may
        # say so. The other two must say what happens instead.
        assert "24,000-step retrain" in written[experiment.GO]
        assert "GE-0020" in written[experiment.NO_GO]
        assert "GE-0020" in written[experiment.INCONCLUSIVE]
        assert "retrain at the committed recipe" not in written[experiment.NO_GO]

    def test_the_paragraph_quotes_the_numbers_it_was_handed(self) -> None:
        verdict = experiment.decide(flat(0.05, 0.01), target=0.0379)
        body = experiment.verdict_paragraph(verdict)
        assert f"{len(verdict.points)} swept threshold" in body
        assert f"{verdict.median_closed:+.0%}" in body

    def test_a_no_go_names_the_residual_that_would_explain_it(self) -> None:
        # The run's own finding about what to do next, which is the part a
        # negative result exists to carry.
        body = experiment.verdict_paragraph(experiment.decide(flat(0.0005, 0.01), target=0.0379))
        assert "gradient p50" in body
        assert "+1.34" in body
        assert "ADR" in body
