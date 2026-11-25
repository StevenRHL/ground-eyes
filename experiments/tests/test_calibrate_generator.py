"""Experiment 11's guard rails: what it splits, and what it claims (GE-0036).

The leakage rule is tested where it lives, in `dipnet.synth.fit` and
`dipnet.eval.populations`. What is pinned here is the part that is this
script's own judgement: how the split-half check divides the blocks, and
whether the write-up's verdict matches the residuals it was handed.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

from dipnet.eval.domain import StripStats
from dipnet.synth import SynthConfig
from dipnet.synth.fit import FitConfig, FitResult, Residual, targets_from

experiment = importlib.import_module("11_calibrate_generator")

REAL_COLUMNS = 360


def stats(gradient: float) -> StripStats:
    return StripStats(
        live_fraction=0.51,
        gradient={50.0: gradient, 90.0: gradient * 2.0, 99.0: gradient * 8.0},
        contrast={4: gradient, 8: gradient * 2.0, 16: gradient * 3.0},
        run_length_mean=2.0,
        column_gain_std=0.3,
        depth_spectrum_slope=-1.5,
    )


def row(population: str, md_start_m: float, gradient: float = 0.09) -> Any:  # noqa: ANN401
    return experiment.Measured(population=population, md_start_m=md_start_m, stats=stats(gradient))


def residual(name: str, standardised: float, *, tolerance: float = 1.0) -> Residual:
    return Residual(
        name=name,
        real=0.09,
        synthetic=0.09 - standardised * 0.05,
        spread=0.05,
        standardised=standardised,
        tolerance_spreads=tolerance,
    )


def result(residuals: tuple[Residual, ...], **overrides: Any) -> FitResult:  # noqa: ANN401
    fields: dict[str, Any] = {
        "knobs": {"background.fractal_amplitude": 0.9},
        "started_from": {"background.fractal_amplitude": 0.25},
        "cost_before": 16.4,
        "cost_after": 2.5,
        "residuals": residuals,
        "evaluations": 79,
    }
    fields.update(overrides)
    return FitResult(**fields)


class TestTheSplitHalfIsWithinEachWell:
    def test_each_population_contributes_to_both_halves(self) -> None:
        # Pooling first would put all of 58-32 in one half, so the stability
        # measured would be the difference between two *wells* rather than
        # between two depths of the same rock - the opposite of what ADR 0003
        # decision 4 asks for.
        rows = [row("real-fine-tune", 1800.0 + i * 2.0) for i in range(6)] + [
            row("real-58-32", 2252.0 + i * 2.0) for i in range(4)
        ]
        shallow, deep = experiment.halves(rows)
        assert {r.population for r in shallow} == {"real-fine-tune", "real-58-32"}
        assert {r.population for r in deep} == {"real-fine-tune", "real-58-32"}

    def test_the_halves_are_split_by_depth_not_by_order(self) -> None:
        rows = [row("real-fine-tune", depth) for depth in (1806.0, 1800.0, 1804.0, 1802.0)]
        shallow, deep = experiment.halves(rows)
        assert max(r.md_start_m for r in shallow) < min(r.md_start_m for r in deep)

    def test_every_block_lands_in_exactly_one_half(self) -> None:
        rows = [row("real-fine-tune", 1800.0 + i * 2.0) for i in range(7)]
        shallow, deep = experiment.halves(rows)
        assert len(shallow) + len(deep) == len(rows)
        assert not {id(r) for r in shallow} & {id(r) for r in deep}

    def test_one_block_populations_go_to_the_deep_half_rather_than_vanish(self) -> None:
        shallow, deep = experiment.halves([row("real-58-32", 2252.0)])
        assert len(shallow) + len(deep) == 1

    def test_a_measured_row_is_what_the_fit_takes(self) -> None:
        population, measured = row("real-fine-tune", 1800.0).row
        assert population == "real-fine-tune"
        assert isinstance(measured, StripStats)
        # And it is accepted by the thing that enforces the leakage rule.
        targets_from([row("real-fine-tune", 1800.0).row], statistics=("gradient p50",))


class TestTheGeneratorIsComparedAtTheRealWidth:
    def test_strips_are_widened_to_the_real_column_count(self) -> None:
        # The committed file draws 180 and the real deliverable is 360. Small
        # for accuracy, not small for a per-pixel texture statistic measured
        # across azimuth.
        widened = experiment.at_real_width(SynthConfig.from_yaml())
        assert widened.strip.azimuth_samples == REAL_COLUMNS

    def test_nothing_else_about_the_strip_changes(self) -> None:
        base = SynthConfig.from_yaml()
        widened = experiment.at_real_width(base)
        assert widened.strip.depth_samples == base.strip.depth_samples
        assert widened.strip.sample_spacing_m == base.strip.sample_spacing_m
        assert widened.background == base.background
        assert widened.features == base.features


class TestTheWriteUpMatchesItsResiduals:
    @staticmethod
    def note_for(residuals: tuple[Residual, ...]) -> str:
        config = FitConfig.from_yaml()
        targets = targets_from(
            [row("real-fine-tune", 1800.0).row, row("real-58-32", 2252.0, 0.11).row],
            statistics=config.statistics,
        )
        fitted = result(residuals)
        body = experiment.note(fitted, targets, config, shallow=fitted, deep=fitted)
        return str(body)

    def test_all_matched_says_so(self) -> None:
        body = self.note_for((residual("gradient p50", 0.3), residual("contrast 8px", -0.2)))
        assert "Every fitted statistic lands inside tolerance" in body
        assert "will not come inside tolerance" not in body

    def test_an_unmatched_statistic_is_named_with_its_number(self) -> None:
        body = self.note_for((residual("gradient p50", 1.14), residual("contrast 8px", -0.33)))
        assert "1 of 2 statistics will not come inside tolerance" in body
        assert "`gradient p50` at +1.14" in body
        assert "contrast 8px` at" not in body

    def test_the_unmatched_are_named_worst_first(self) -> None:
        body = self.note_for(
            (
                residual("contrast 8px", 1.2),
                residual("gradient p50", 2.4),
                residual("run length", 1.1),
            )
        )
        first = body.index("`gradient p50` at")
        assert first < body.index("`contrast 8px` at") < body.index("`run length` at")

    def test_it_never_claims_a_better_model(self) -> None:
        # A texture statistic moving closer to real is not a model result, and
        # ADR 0003 decision 6 voids every synthetic row until the baseline is
        # re-run on the new generator.
        body = self.note_for((residual("gradient p50", 0.3),))
        assert "trains nothing" in body
        assert "decision 6" in body

    def test_it_records_what_was_held_fixed_and_why(self) -> None:
        body = self.note_for((residual("gradient p50", 0.3),))
        assert "features.contrast" in body
        assert "pad_coverage" in body

    def test_it_names_the_populations_it_fitted_against(self) -> None:
        body = self.note_for((residual("gradient p50", 0.3),))
        assert "real-58-32" in body
        assert "real-fine-tune" in body

    def test_it_says_the_test_well_was_not_loaded(self) -> None:
        body = self.note_for((residual("gradient p50", 0.3),))
        assert "never a 16A test depth" in body


class TestTheTables:
    def test_a_knob_that_moved_reports_its_factor(self) -> None:
        rendered = experiment.knob_table(result((residual("gradient p50", 0.3),)))
        assert "0.25" in rendered
        assert "**0.9**" in rendered
        assert "x3.60" in rendered

    def test_a_knob_that_did_not_move_says_unchanged(self) -> None:
        fitted = result(
            (residual("gradient p50", 0.3),),
            knobs={"artefacts.button_noise.sigma": 0.04},
            started_from={"artefacts.button_noise.sigma": 0.04},
        )
        assert "unchanged" in experiment.knob_table(fitted)

    def test_an_unmeasurable_statistic_renders_as_not_applicable(self) -> None:
        rendered = experiment.residual_table((residual("contrast 16px", math.nan),))
        assert "n/a" in rendered

    def test_the_matched_column_is_readable_either_way(self) -> None:
        rendered = experiment.residual_table(
            (residual("gradient p50", 0.3), residual("contrast 8px", 2.0))
        )
        assert "| yes |" in rendered
        assert "| **no** |" in rendered

    def test_stability_reports_the_disagreement_between_halves(self) -> None:
        shallow = result((), knobs={"background.fractal_amplitude": 0.9})
        deep = result((), knobs={"background.fractal_amplitude": 1.2})
        rendered = experiment.stability_table(shallow, deep, ["background.fractal_amplitude"])
        assert "0.9" in rendered
        assert "1.2" in rendered
        assert "25%" in rendered

    def test_identical_halves_report_no_disagreement(self) -> None:
        same = result((), knobs={"background.fractal_amplitude": 0.9})
        rendered = experiment.stability_table(same, same, ["background.fractal_amplitude"])
        assert "0%" in rendered
