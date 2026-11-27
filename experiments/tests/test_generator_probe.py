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
import json
from pathlib import Path

import pytest
from dipnet.model.train import synth_fingerprint
from dipnet.synth import SynthConfig
from dipnet.synth.fit import FitConfig

experiment = importlib.import_module("12_generator_probe")

BEFORE_FINGERPRINT = "80b6fcadc779cd9a"
"""The by-eye generator every recorded model row was trained on.

Pinned because it is an identity and not a current value: 07-model-synthetic,
07-fit-and-accuracy and 06-ensemble-test all describe a model trained on this
exact configuration, so if this digest moves, those rows stop having a
generator and the probe stops having a baseline.

**Re-pinned by GE-0059, which changed the fingerprint scheme rather than the
generator.** `synth_fingerprint` used to hash the config alone; it now covers
the generator's code too, because GE-0058 changed what every synthetic pixel
is worth without moving the old digest by a character. So the same by-eye
configuration now digests to this string instead of to
:data:`LEGACY_BEFORE_FINGERPRINT`.
"""

LEGACY_BEFORE_FINGERPRINT = "a9f9c01d83fa38a7"
"""What the by-eye generator digested to under the config-only scheme.

Kept, and not merely deleted, because it is what `docs/results.md`'s
`12-generator-probe` table records and what `models/ge0036-probe-before.pt`
physically carries. Those are historical facts about artefacts on disk and are
still correct; they are simply written in the old scheme. A reader who
recomputes a fingerprint today and compares it with that table needs both
strings to make sense of the difference.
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

    def test_the_scheme_change_is_not_a_generator_change(self) -> None:
        """The two schemes must not collide, and the old string must not come back.

        If `before.fingerprint` ever equalled the legacy string again, the
        config-only scheme would be back and GE-0058's class of defect would be
        undetectable once more.
        """
        before, _ = experiment.members()
        assert before.fingerprint != LEGACY_BEFORE_FINGERPRINT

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
        assert verdict.worsened
        assert not verdict.improved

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

    def test_only_a_before_model_exactly_on_target_is_not_applicable(self) -> None:
        """`None` means "no distance to close", which is now a single case.

        Widened by GE-0061. This used to return `None` whenever the
        before-model was at *or below* the target, which on the real grid was
        8 of 11 thresholds - so the rule scored nothing over most of its own
        range, including the 0.9995 `configs/predict.yaml` serves.
        """
        assert point(0.99, 0.0379, 0.0379, 0.001).closed_share(0.0379) is None
        assert point(0.99, 0.116, 0.080, 0.001).closed_share(0.0379) is not None
        assert point(0.99, 0.02, 0.01, 0.001).closed_share(0.0379) is not None

    def test_below_the_target_a_thinner_mask_scores_as_moving_away(self) -> None:
        """The defect GE-0061 fixed, in one assertion.

        Before-model at 2% against a 3.79% target is already under it, so
        thinning to 1% moves further away. The superseded rule called this the
        best possible outcome and refused to score it at the same time.
        """
        away = point(0.99, 0.02, 0.01, 0.001)
        assert away.difference > 0, "the mask did get thinner"
        assert away.improvement(0.0379) < 0, "and that took it further from the target"
        share = away.closed_share(0.0379)
        assert share is not None
        assert share < 0

    def test_above_the_target_the_widened_share_agrees_with_the_old_formula(self) -> None:
        """GE-0061 must not have moved the regime it was not about.

        Where both models sit above the target, the distance closed is exactly
        `before - after`, so the widened definition has to reproduce the old
        `difference / (before - target)` to the last decimal.
        """
        target = 0.0379
        for after in (0.100, 0.080, 0.050, 0.0379):
            above = point(0.99, 0.116, after, 0.001)
            legacy = above.difference / (above.before - target)
            assert above.closed_share(target) == pytest.approx(legacy)

    def test_the_median_is_taken_over_applicable_thresholds_only(self) -> None:
        """Every threshold with a distance to the target counts (GE-0061).

        This used to assert that 8 of these 11 were *inapplicable*, because the
        before-model sits under the target at nine of them. That was the
        defect: the rule declined to score most of its own grid, so a median
        over two thresholds decided a retrain.
        """
        points = (
            point(0.5, 0.150, 0.458, 0.117),
            point(0.8, 0.066, 0.179, 0.072),
            *(point(0.9 + 0.01 * index, 0.030, 0.056, 0.024) for index in range(9)),
        )
        verdict = experiment.decide(points, target=0.0379)
        assert verdict.n_applicable == len(points)
        assert verdict.median_closed is not None
        assert verdict.median_closed < 0, "every one of these moves away from the target"

    def test_a_before_model_exactly_on_target_is_the_only_inapplicable_case(self) -> None:
        """There is no share of zero distance, so that threshold is excluded.

        The whole grid on target is the only way to get no median at all, and
        it means the before-model already marks exactly what it was trained to.
        """
        target = 0.0379
        points = tuple(point(0.9 + 0.01 * index, target, target, 0.001) for index in range(10))
        verdict = experiment.decide(points, target=target)
        assert verdict.median_closed is None
        assert verdict.n_applicable == 0
        assert verdict.outcome == experiment.NO_GO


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

    def test_a_wrong_way_no_go_is_not_written_as_the_null_result(self) -> None:
        # The defect this test exists for. The probe's first run moved the
        # density massively the *wrong* way, and the no-go paragraph published
        # "the texture fit did not change what the network does on real
        # granite" - which was false, and the opposite of the finding.
        verdict = experiment.decide(flat(-0.3, 0.1), target=0.0379)
        assert verdict.outcome == experiment.NO_GO
        body = experiment.verdict_paragraph(verdict)
        assert "did not change what the network does" not in body
        assert "the wrong way" in body
        assert "less selective" in body
        # It must still decline the GPU, like any no-go.
        assert not verdict.retrain
        assert "do not run" in body

    def test_a_genuine_null_result_still_reads_as_one(self) -> None:
        # The other no-go: nothing separated at all. This one *is* the null
        # result and should say so.
        verdict = experiment.decide(flat(0.0005, 0.01), target=0.0379)
        assert verdict.outcome == experiment.NO_GO
        assert not verdict.worsened
        body = experiment.verdict_paragraph(verdict)
        assert "did not change what the network does" in body
        assert "the wrong way" not in body

    def test_a_wrong_way_no_go_quotes_its_worst_threshold(self) -> None:
        """Every separated threshold moving *away* from the target.

        Both halves matter after GE-0061, and they used to look the same: the
        first point fattens further above the target, the rest thin further
        below it. The old rule read the second group as the right direction
        because the mask got smaller.
        """
        points = (
            point(0.5, 0.150, 0.458, 0.05),
            *(point(0.9 + 0.01 * index, 0.030, 0.010, 0.002) for index in range(9)),
        )
        verdict = experiment.decide(points, target=0.0379)
        assert verdict.outcome == experiment.NO_GO
        assert len(verdict.worsened) == len(verdict.separated)
        body = experiment.verdict_paragraph(verdict)
        assert "45.80%" in body or "45.81%" in body
        assert "15.00%" in body

    def test_thinning_below_the_target_is_no_longer_the_right_direction(self) -> None:
        """The same curve the old rule called a go, which it is not.

        Before-model at 3% against a 3.79% target, thinning to 1%: the mask
        shrinks at every threshold and moves away from what the generator draws
        at every threshold. The old directional test counted this as a clean
        downward move over the whole grid.
        """
        points = tuple(point(0.9 + 0.01 * index, 0.030, 0.010, 0.002) for index in range(10))
        verdict = experiment.decide(points, target=0.0379)
        assert len(verdict.thinner) == len(verdict.separated), "the old rule saw a clean sweep"
        assert not verdict.improved
        assert verdict.outcome == experiment.NO_GO

    def test_a_no_go_names_the_residual_that_would_explain_it(self) -> None:
        # The run's own finding about what to do next, which is the part a
        # negative result exists to carry.
        body = experiment.verdict_paragraph(experiment.decide(flat(0.0005, 0.01), target=0.0379))
        assert "gradient p50" in body
        assert "+1.34" in body
        assert "ADR" in body


class TestAMeasurementSurvivesTheProcess:
    """A re-record must not cost the GPU again, which is what `--from-json` is for."""

    @staticmethod
    def member(name: str, densities: dict[float, float]) -> object:
        return experiment.MemberResult(
            name=name,
            label=f"{name} generator",
            fingerprint="0" * 16,
            stored_fingerprint="0" * 16,
            threshold=0.9,
            steps=1500,
            own_density=0.0379,
            density=densities,
            per_block={k: (v, v * 1.1, v * 0.9) for k, v in densities.items()},
            f1=dict.fromkeys(densities, 0.2),
            features_per_block=dict.fromkeys(densities, 40.0),
            saturated=dict.fromkeys(densities, True),
        )

    def measurement(self) -> object:
        grid = (0.5, 0.99)
        return experiment.Measurement(
            before=self.member("before", {0.5: 0.150, 0.99: 0.005}),
            after=self.member("after", {0.5: 0.458, 0.99: 0.006}),
            grid=grid,
            target=0.0379,
            seed=0,
            n_blocks=47,
            n_expert=53,
        )

    def test_it_round_trips_through_json(self, tmp_path: object) -> None:
        original = self.measurement()
        path = original.write(tmp_path / "probe.json")  # type: ignore[attr-defined,operator]
        read = experiment.Measurement.read(path)
        assert read.grid == original.grid  # type: ignore[attr-defined]
        assert read.target == pytest.approx(original.target)  # type: ignore[attr-defined]
        assert read.n_blocks == original.n_blocks  # type: ignore[attr-defined]
        assert read.before.density == original.before.density  # type: ignore[attr-defined]
        assert read.after.per_block == original.after.per_block  # type: ignore[attr-defined]
        assert read.before.saturated == original.before.saturated  # type: ignore[attr-defined]

    def test_the_verdict_is_the_same_either_way(self, tmp_path: object) -> None:
        # The point of persisting it: the decision must not depend on whether
        # the numbers came from a GPU or from a file.
        original = self.measurement()
        live = experiment.decide(
            experiment.curve(original.before, original.after, original.grid),  # type: ignore[attr-defined]
            target=original.target,  # type: ignore[attr-defined]
        )
        path = original.write(tmp_path / "probe.json")  # type: ignore[attr-defined,operator]
        read = experiment.Measurement.read(path)
        replayed = experiment.decide(
            experiment.curve(read.before, read.after, read.grid), target=read.target
        )
        assert replayed.outcome == live.outcome
        assert replayed.n_applicable == live.n_applicable

    def test_it_refuses_another_run_s_json(self, tmp_path: object) -> None:
        # A file keyed to a different run would otherwise be re-recorded under
        # this run's name, which is how a row comes to describe something else.
        path = tmp_path / "other.json"  # type: ignore[operator]
        path.write_text('{"run": "08-real-threshold"}', encoding="utf-8")
        with pytest.raises(ValueError, match="12-generator-probe"):
            experiment.Measurement.read(path)


class TestComparisonsAreDeclaredNotHardcoded:
    """GE-0060 replaced a hardcoded pair with a registry.

    The pair could express only the comparison it was written for, and GE-0058
    needed a different one - so the next generator change would have meant
    editing the script's internals again.
    """

    def test_both_comparisons_are_registered(self) -> None:
        assert set(experiment.COMPARISONS) == {"ge0036", "ge0058"}

    def test_each_comparison_has_its_own_row(self) -> None:
        """Otherwise one would overwrite the other's row in docs/results.md."""
        names = {key: builder().run_name for key, builder in experiment.COMPARISONS.items()}
        assert len(set(names.values())) == len(names)
        assert set(names.values()) <= experiment.KNOWN_RUN_NAMES

    def test_each_comparison_has_its_own_measurement_file(self) -> None:
        paths = {key: experiment.json_path(key) for key in experiment.COMPARISONS}
        assert len(set(paths.values())) == len(paths)

    def test_each_comparison_has_its_own_figure(self) -> None:
        """A shared figure path leaves a row pointing at someone else's curves.

        This happened: the first GE-0058 run overwrote GE-0036's figure, and the
        row still read as if it were its own.
        """
        paths = {key: experiment.figure_path(key) for key in experiment.COMPARISONS}
        assert len(set(paths.values())) == len(paths)
        assert experiment.figure_path("ge0036") == experiment.FIGURE_PATH

    def test_ge0036_is_still_the_default_and_still_trainable(self) -> None:
        assert experiment.COMPARISONS["ge0036"]().trainable
        assert experiment.COMPARISONS["ge0036"]().run_name == experiment.RUN_NAME


class TestTheEmissionComparisonCannotLieAboutItself:
    def test_it_is_not_trainable(self) -> None:
        """Its before arm's generator code is deleted, so training is a wrong number."""
        assert not experiment.COMPARISONS["ge0058"]().trainable

    def test_training_it_is_refused(self) -> None:
        refusal = experiment.refuse(experiment.COMPARISONS["ge0058"](), score_only=False)
        assert refusal is not None
        assert "--score-only" in refusal

    def test_scoring_it_is_allowed(self) -> None:
        assert experiment.refuse(experiment.COMPARISONS["ge0058"](), score_only=True) is None

    def test_both_arms_share_the_generator_so_the_labels_never_moved(self) -> None:
        """The attribution the whole probe rests on.

        GE-0058 changed pixel *values*, not where features are, so both arms
        carry the same config and therefore the same class masks. A density
        difference on real rock is then attributable to the emission alone.
        """
        comparison = experiment.COMPARISONS["ge0058"]()
        assert comparison.before.generator == comparison.after.generator

    def test_the_before_arm_declares_a_fingerprint_no_generator_produces(self) -> None:
        comparison = experiment.COMPARISONS["ge0058"]()
        assert comparison.before.declared_fingerprint == experiment.CLIPPED_GENERATOR_FINGERPRINT
        assert comparison.before.fingerprint != comparison.after.fingerprint
        assert comparison.after.fingerprint == synth_fingerprint(SynthConfig.from_yaml())

    def test_the_declared_fingerprint_is_not_recomputable(self) -> None:
        """Which is the reason it is a literal rather than derived.

        If this ever became computable again, the clipped generator would be
        back in the code.
        """
        assert (
            synth_fingerprint(SynthConfig.from_yaml()) != experiment.CLIPPED_GENERATOR_FINGERPRINT
        )


class TestASavedMeasurementNamesItsRow:
    def test_an_unknown_run_name_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "other.json"
        path.write_text(json.dumps({"run": "05-first-real-eval"}), encoding="utf-8")
        with pytest.raises(ValueError, match="not one of"):
            experiment.Measurement.read(path)
