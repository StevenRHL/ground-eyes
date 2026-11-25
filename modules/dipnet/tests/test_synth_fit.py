"""Fitting the generator's texture (GE-0036, ADR 0003).

The guard rail first: a generator fitted against the 16A test blocks is a
test-trained model whose leakage sits in a YAML file rather than in a training
command, where nobody would look for it. ADR 0003 decision 3 asks each ticket
that fits anything to assert that rather than comment it, so the first class
here is that assertion.

The rest cover the objective and the search. Nothing here generates 24 strips
at full size - the knobs are exercised on tiny strips, and the real fit runs in
`experiments/11_calibrate_generator.py`.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
from dipnet.eval.domain import DomainConfig, StripStats, flatten
from dipnet.synth import SynthConfig
from dipnet.synth.fit import (
    FITTABLE_POPULATIONS,
    FitConfig,
    Targets,
    apply_knobs,
    cost,
    fit,
    knob_value,
    synthetic_statistics,
    targets_from,
)

STATISTICS = ("gradient p50", "contrast 8px")


def stats(gradient: float, contrast: float) -> StripStats:
    return StripStats(
        live_fraction=0.51,
        gradient={50.0: gradient, 90.0: gradient * 2.0, 99.0: gradient * 8.0},
        contrast={4: contrast / 2.0, 8: contrast, 16: contrast * 1.3},
        run_length_mean=2.0,
        column_gain_std=0.3,
        depth_spectrum_slope=-1.5,
    )


def tiny_synth() -> SynthConfig:
    base = SynthConfig.from_yaml()
    return dataclasses.replace(
        base, strip=dataclasses.replace(base.strip, depth_samples=64, azimuth_samples=32)
    )


def tiny_fit_config(**overrides: object) -> FitConfig:
    fields: dict[str, object] = {
        "knobs": {"background.fractal_amplitude": (0.25, 1.0)},
        "statistics": STATISTICS,
        "strips": 2,
        "seed": 0,
        "passes": 1,
        "tolerance_spreads": 1.0,
    }
    fields.update(overrides)
    return FitConfig(**fields)  # type: ignore[arg-type]


class TestTheTestWellIsNeverFitted:
    def test_a_test_population_is_refused_outright(self) -> None:
        with pytest.raises(ValueError, match="real-test"):
            targets_from(
                [("real-fine-tune", stats(0.09, 0.45)), ("real-test", stats(999.0, 999.0))],
                statistics=STATISTICS,
            )

    def test_it_is_refused_rather_than_filtered(self) -> None:
        # Dropping the offending rows silently would let a caller who has
        # misunderstood this function carry on believing they had not.
        with pytest.raises(ValueError, match="decision 3"):
            targets_from([("real-test", stats(0.09, 0.45))], statistics=STATISTICS)

    def test_the_cross_well_set_is_not_fittable_either(self) -> None:
        assert "real-16B(78)-32" not in FITTABLE_POPULATIONS
        assert {"real-fine-tune", "real-58-32"} == FITTABLE_POPULATIONS

    def test_both_wells_the_adr_admits_are_fittable(self) -> None:
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.11, 0.47))],
            statistics=STATISTICS,
        )
        assert targets.populations == ("real-58-32", "real-fine-tune")
        assert targets.blocks == 2  # noqa: PLR2004

    def test_nothing_to_fit_against_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="no real blocks"):
            targets_from([], statistics=STATISTICS)


class TestTargets:
    @staticmethod
    def two_blocks() -> Targets:
        return targets_from(
            [("real-fine-tune", stats(0.08, 0.44)), ("real-58-32", stats(0.10, 0.46))],
            statistics=STATISTICS,
        )

    def test_the_real_value_is_the_mean_over_blocks(self) -> None:
        assert self.two_blocks().real["gradient p50"] == pytest.approx(0.09)

    def test_the_spread_is_the_unit_of_the_comparison(self) -> None:
        targets = self.two_blocks()
        # Synthetic one spread below real must standardise to exactly +1.
        spread = targets.spread["gradient p50"]
        synthetic = {"gradient p50": targets.real["gradient p50"] - spread}
        assert targets.standardised(synthetic, "gradient p50") == pytest.approx(1.0)

    def test_real_above_synthetic_is_positive(self) -> None:
        # The sign convention the published table uses: real minus synthetic.
        targets = self.two_blocks()
        assert targets.standardised({"gradient p50": 0.0}, "gradient p50") > 0.0

    def test_a_constant_statistic_does_not_divide_by_float_noise(self) -> None:
        # `np.nanstd` of identical values is around 1e-16, not 0.0, so a naive
        # division gives a finite number of order 1e15 that sorts to the top of
        # any ranking. GE-0035 shipped exactly this and caught it in review.
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.09, 0.45))],
            statistics=STATISTICS,
        )
        assert math.isnan(targets.standardised({"gradient p50": 0.0}, "gradient p50"))

    def test_an_unmeasured_statistic_is_nan_not_zero(self) -> None:
        assert math.isnan(self.two_blocks().standardised({}, "gradient p50"))


class TestKnobs:
    def test_a_nested_path_is_set_without_touching_its_siblings(self) -> None:
        base = SynthConfig.from_yaml()
        moved = apply_knobs(base, {"artefacts.button_noise.sigma": 0.12})
        assert moved.artefacts.button_noise.sigma == pytest.approx(0.12)
        assert (
            moved.artefacts.button_noise.column_gain_sigma
            == base.artefacts.button_noise.column_gain_sigma
        )
        assert moved.artefacts.pad_gaps == base.artefacts.pad_gaps
        assert moved.features == base.features

    def test_the_original_is_left_alone(self) -> None:
        base = SynthConfig.from_yaml()
        before = base.background.fractal_amplitude
        apply_knobs(base, {"background.fractal_amplitude": 1.5})
        assert base.background.fractal_amplitude == before

    def test_an_integer_knob_stays_an_integer(self) -> None:
        # The grids are floats because YAML lists are, but `fractal_octaves`
        # indexes a loop and a float would raise inside the generator.
        moved = apply_knobs(SynthConfig.from_yaml(), {"background.fractal_octaves": 7.0})
        assert isinstance(moved.background.fractal_octaves, int)
        assert moved.background.fractal_octaves == 7  # noqa: PLR2004

    def test_a_value_the_generator_would_refuse_raises_here(self) -> None:
        # Every level is rebuilt with `dataclasses.replace`, so each nested
        # `__post_init__` runs and a nonsense grid point fails loudly.
        with pytest.raises(ValueError, match="octave"):
            apply_knobs(SynthConfig.from_yaml(), {"background.fractal_octaves": 0.0})

    def test_a_knob_reads_back_what_was_written(self) -> None:
        moved = apply_knobs(SynthConfig.from_yaml(), {"background.fractal_gain": 0.8})
        assert knob_value(moved, "background.fractal_gain") == pytest.approx(0.8)


class TestTheObjective:
    @staticmethod
    def targets() -> Targets:
        return targets_from(
            [("real-fine-tune", stats(0.08, 0.44)), ("real-58-32", stats(0.10, 0.46))],
            statistics=STATISTICS,
        )

    def test_matching_real_exactly_costs_nothing(self) -> None:
        targets = self.targets()
        assert cost(dict(targets.real), targets, STATISTICS) == pytest.approx(0.0)

    def test_a_bigger_gap_costs_more(self) -> None:
        targets = self.targets()
        near = cost({**targets.real, "gradient p50": 0.085}, targets, STATISTICS)
        far = cost({**targets.real, "gradient p50": 0.0}, targets, STATISTICS)
        assert far > near

    def test_it_is_squared_so_one_large_gap_beats_several_small_ones(self) -> None:
        targets = self.targets()
        spread = targets.spread["gradient p50"]
        one_big = cost(
            {**targets.real, "gradient p50": targets.real["gradient p50"] - 2 * spread},
            targets,
            STATISTICS,
        )
        assert one_big == pytest.approx(4.0)

    def test_a_statistic_outside_the_list_is_ignored(self) -> None:
        targets = self.targets()
        with_extra = {**targets.real, "run length": 99.0}
        assert cost(with_extra, targets, STATISTICS) == pytest.approx(0.0)

    def test_an_unmeasurable_statistic_does_not_poison_the_total(self) -> None:
        targets = self.targets()
        assert cost({"gradient p50": targets.real["gradient p50"]}, targets, STATISTICS) == (
            pytest.approx(0.0)
        )


class TestTheSearch:
    def test_the_same_seeds_give_the_same_statistics_twice(self) -> None:
        # The whole reason the seeds are fixed: two candidate settings must be
        # compared on the same strips or the sampling noise reads as a result.
        synth, domain = tiny_synth(), DomainConfig.from_yaml()
        first = synthetic_statistics(synth, domain, strips=2, seed=0)
        second = synthetic_statistics(synth, domain, strips=2, seed=0)
        assert first.keys() == second.keys()
        # Compared nan-aware: a contrast window wider than the gaps on these
        # deliberately tiny strips is unmeasurable, and nan != nan.
        for name, value in first.items():
            other = second[name]
            assert value == pytest.approx(other) or (math.isnan(value) and math.isnan(other))

    def test_different_seeds_give_different_statistics(self) -> None:
        synth, domain = tiny_synth(), DomainConfig.from_yaml()
        assert synthetic_statistics(synth, domain, strips=2, seed=0) != synthetic_statistics(
            synth, domain, strips=2, seed=100
        )

    def test_the_statistics_are_the_ones_the_tables_name(self) -> None:
        produced = synthetic_statistics(tiny_synth(), DomainConfig.from_yaml(), strips=2, seed=0)
        assert set(produced) == set(flatten(stats(0.09, 0.45)))

    def test_the_fit_never_makes_the_cost_worse(self) -> None:
        # Coordinate descent keeps a grid point only if it beats the best so
        # far, so the committed configuration is a floor.
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.09, 0.47))],
            statistics=STATISTICS,
        )
        result = fit(tiny_synth(), targets, config=tiny_fit_config())
        assert result.cost_after <= result.cost_before

    def test_it_reports_where_it_started(self) -> None:
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.09, 0.47))],
            statistics=STATISTICS,
        )
        result = fit(tiny_synth(), targets, config=tiny_fit_config())
        committed = SynthConfig.from_yaml().background.fractal_amplitude
        assert result.started_from["background.fractal_amplitude"] == pytest.approx(committed)

    def test_every_statistic_gets_a_residual(self) -> None:
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.09, 0.47))],
            statistics=STATISTICS,
        )
        result = fit(tiny_synth(), targets, config=tiny_fit_config())
        assert tuple(r.name for r in result.residuals) == STATISTICS
        assert len(result.matched) + len(result.unmatched) == len(STATISTICS)

    def test_unmatched_residuals_come_worst_first(self) -> None:
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.09, 0.47))],
            statistics=STATISTICS,
        )
        result = fit(tiny_synth(), targets, config=tiny_fit_config())
        sizes = [abs(r.standardised) for r in result.unmatched]
        assert sizes == sorted(sizes, reverse=True)


class TestTheFitConfig:
    def test_the_committed_file_loads(self) -> None:
        config = FitConfig.from_yaml()
        assert config.knobs
        assert config.statistics
        assert config.tolerance_spreads > 0.0

    def test_the_control_is_never_fitted_against(self) -> None:
        # `live fraction` is pad geometry. GE-0035's first write-up was
        # generated pointing at it, which is the error the control exists to
        # catch, and GE-0048 measured 51% on 16A against 66% on 58-32 - so
        # there is no single real value to match even in principle.
        assert "live fraction" not in FitConfig.from_yaml().statistics

    def test_no_physics_knob_is_fittable(self) -> None:
        # ADR 0003 decision 2. The sinusoid equation, the dip conventions, the
        # sample spacing and the hole diameter stay as measured constants.
        physics = ("strip.sample_spacing_m", "strip.hole_diameter_m", "features.dip_deg")
        assert not set(FitConfig.from_yaml().knobs) & set(physics)
        assert not any(path.startswith("strip.") for path in FitConfig.from_yaml().knobs)

    def test_every_fitted_knob_exists_on_the_config(self) -> None:
        # A typo in the YAML would otherwise only surface mid-search.
        synth = SynthConfig.from_yaml()
        for path in FitConfig.from_yaml().knobs:
            assert isinstance(knob_value(synth, path), float)

    def test_every_fitted_statistic_is_one_the_measurement_produces(self) -> None:
        produced = set(flatten(stats(0.09, 0.45)))
        assert set(FitConfig.from_yaml().statistics) <= produced

    def test_the_knobs_held_fixed_are_named_with_a_reason(self) -> None:
        held = FitConfig.from_yaml().held_fixed
        assert "features.contrast" in held
        assert len(held["features.contrast"]) > 40  # noqa: PLR2004

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("strips", 1),
            ("passes", 0),
            ("tolerance_spreads", 0.0),
            ("knobs", {}),
            ("statistics", ()),
        ],
    )
    def test_a_setting_that_would_break_the_search_is_refused(
        self, field: str, value: object
    ) -> None:
        with pytest.raises(ValueError, match=".+"):
            tiny_fit_config(**{field: value})


class TestTheBaselineIsStated:
    """GE-0036: the fit writes its answer into the file it would otherwise read.

    `configs/synth.yaml` is where the fitted values land, so a fit that took
    its "before" from the committed config would, on the second run, report
    its own previous answer as the baseline - and the recorded correction
    would quietly become zero. ADR 0003 decision 6 guarantees re-runs, so this
    had to be stated rather than read.
    """

    def test_the_committed_file_names_the_by_eye_values(self) -> None:
        baseline = FitConfig.from_yaml().baseline
        assert baseline
        # GE-0015 chose 0.25 by eye; that is what the row reports against.
        assert baseline["background.fractal_amplitude"] == pytest.approx(0.25)

    def test_every_baseline_entry_is_a_knob_being_fitted(self) -> None:
        config = FitConfig.from_yaml()
        assert set(config.baseline) <= set(config.knobs)

    def test_the_search_starts_from_the_baseline_not_the_committed_value(self) -> None:
        synth = tiny_synth()
        moved = apply_knobs(synth, {"background.fractal_amplitude": 1.6})
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.09, 0.47))],
            statistics=STATISTICS,
        )
        config = tiny_fit_config(baseline={"background.fractal_amplitude": 0.25})
        result = fit(moved, targets, config=config)
        assert result.started_from["background.fractal_amplitude"] == pytest.approx(0.25)

    def test_without_a_baseline_it_falls_back_to_the_committed_value(self) -> None:
        synth = apply_knobs(tiny_synth(), {"background.fractal_amplitude": 1.6})
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.09, 0.47))],
            statistics=STATISTICS,
        )
        result = fit(synth, targets, config=tiny_fit_config())
        assert result.started_from["background.fractal_amplitude"] == pytest.approx(1.6)

    def test_the_reported_before_is_stable_across_a_refit(self) -> None:
        # The whole point: fitting, writing the answer back, and fitting again
        # must not change what the row says the baseline cost.
        targets = targets_from(
            [("real-fine-tune", stats(0.09, 0.45)), ("real-58-32", stats(0.09, 0.47))],
            statistics=STATISTICS,
        )
        config = tiny_fit_config(baseline={"background.fractal_amplitude": 0.25})
        first = fit(tiny_synth(), targets, config=config)
        written = apply_knobs(tiny_synth(), dict(first.knobs))
        second = fit(written, targets, config=config)
        assert second.cost_before == pytest.approx(first.cost_before)
