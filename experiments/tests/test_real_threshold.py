"""Experiment 8's guard rails: the sweep must not be able to see a test depth (GE-0033).

The run itself needs the 4.8 GB archive that is deliberately not in the
repository, so what is pinned here is the part that would produce a *wrong
number rather than an error*: a threshold fitted on the test well would be
leakage, and it would look exactly like a legitimate result.

The test reads the committed `configs/splits.yaml` rather than a planted split,
because the claim being protected is about that file's fine-tune block and not
about an example.
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dipnet.eval import EvalConfig, evaluate
from dipnet.eval.splits import load_splits, picks_inside
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick

experiment = importlib.import_module("08_real_threshold")

WELL = "16A(78)-32"
HOLE_D_M = 0.2159
COLUMNS = 36
COARSE_SPACING_M = 0.1
"""Depth step of the stand-in image.

Nothing here crops a strip - `fitted_blocks` reads only the image's depth
range - so a coarse image covers hundreds of metres in a few thousand rows
instead of the hundred thousand the real sampling would need.
"""

SHORT_RUN_BLOCKS = 3
"""Blocks a `--blocks` run asks for, as a named value rather than a literal."""

CEILING = 40
"""The fitter's `max_features` in `configs/fit.yaml`, named here so the stub is readable."""

OUTSIDE_PICK_DEPTHS = (1700.0, 1799.0, 1901.0, 1950.0, 2500.0)
INSIDE_PICK_DEPTHS = (1805.0, 1850.0, 1895.0)


def pick_at(md_m: float) -> Pick:
    return Pick(
        well=WELL,
        md_m=md_m,
        dip_deg=45.0,
        azimuth_deg=100.0,
        label="Conductive fracture",
        feature_type="conductive_fracture",
    )


def coarse_image(*, start_m: float, stop_m: float) -> FmiImage:
    """An image covering ``[start_m, stop_m)``, sampled coarsely."""
    rows = int((stop_m - start_m) / COARSE_SPACING_M)
    pad = np.ones((rows, COLUMNS), dtype=bool)
    pad[:, : COLUMNS // 9] = False
    values = np.ones((rows, COLUMNS))
    values[~pad] = np.nan
    return FmiImage(
        image=values,
        depth_m=np.asarray(start_m + np.arange(rows) * COARSE_SPACING_M, dtype=np.float64),
        azimuth_deg=np.linspace(0.0, 360.0, COLUMNS, endpoint=False),
        pad_mask=pad,
        azimuth_reference=AzimuthReference.UNKNOWN,
        well=WELL,
        hole_diameter_m=HOLE_D_M,
    )


class TestTheSweepCannotSeeATestDepth:
    def test_every_block_lies_inside_the_fine_tune_interval(self) -> None:
        # The criterion this experiment exists under: a threshold fitted on a
        # test depth is leakage that looks like a result.
        fine_tune = load_splits().fine_tune
        assert fine_tune.include_md_range_m is not None
        low, high = fine_tune.include_md_range_m

        # An image covering far more of the well than the split allows.
        image = coarse_image(start_m=low - 200.0, stop_m=high + 200.0)
        picks = [pick_at(depth) for depth in (*OUTSIDE_PICK_DEPTHS, *INSIDE_PICK_DEPTHS)]

        blocks = experiment.fitted_blocks(image, fine_tune, picks, count=None)

        assert blocks
        for block in blocks:
            assert block.md_start_m >= low
            assert block.md_stop_m <= high

    def test_a_shortened_run_is_still_inside_it(self) -> None:
        # `--blocks` takes an evenly spaced subset, which must not reach past
        # the ends of the interval either.
        fine_tune = load_splits().fine_tune
        assert fine_tune.include_md_range_m is not None
        low, high = fine_tune.include_md_range_m
        image = coarse_image(start_m=low - 200.0, stop_m=high + 200.0)
        picks = [pick_at(depth) for depth in (*OUTSIDE_PICK_DEPTHS, *INSIDE_PICK_DEPTHS)]

        blocks = experiment.fitted_blocks(image, fine_tune, picks, count=SHORT_RUN_BLOCKS)

        assert 0 < len(blocks) <= SHORT_RUN_BLOCKS
        assert all(low <= block.md_start_m and block.md_stop_m <= high for block in blocks)

    def test_expert_picks_outside_the_scored_blocks_are_not_counted(self) -> None:
        # Otherwise recall measures how much of the well the run visited.
        fine_tune = load_splits().fine_tune
        assert fine_tune.include_md_range_m is not None
        low, high = fine_tune.include_md_range_m
        image = coarse_image(start_m=low - 200.0, stop_m=high + 200.0)
        picks = [pick_at(depth) for depth in (*OUTSIDE_PICK_DEPTHS, *INSIDE_PICK_DEPTHS)]

        blocks = experiment.fitted_blocks(image, fine_tune, picks, count=None)
        counted = picks_inside(fine_tune.picks(picks), blocks)

        assert {pick.md_m for pick in counted} <= set(INSIDE_PICK_DEPTHS)
        assert not {pick.md_m for pick in counted} & set(OUTSIDE_PICK_DEPTHS)


class TestSaturationIsReadable:
    """The finding this run reports rests on knowing when the fitter hit its cap."""

    @staticmethod
    def scored(*, features: float) -> Any:  # noqa: ANN401 - the module is imported dynamically
        """A real `Scored`, scored over nothing: only the pick count matters here."""
        empty = evaluate([], [], config=EvalConfig.from_yaml(), name="stub")
        return experiment.Scored(
            threshold=0.9,
            report=empty,
            shallow=empty,
            deep=empty,
            density=0.1,
            features_per_block=features,
            ceiling=CEILING,
        )

    def test_a_block_at_the_ceiling_counts_as_saturated(self) -> None:
        assert self.scored(features=float(CEILING)).saturated

    def test_a_count_below_the_ceiling_does_not(self) -> None:
        assert not self.scored(features=12.3).saturated

    def test_the_two_halves_disagreeing_shows_up_as_a_gap(self) -> None:
        # A value fitted on 100 m and 54 picks has to be reported with how far
        # it travels across the block (ADR 0003 decision 4), so this must not
        # silently read zero.
        config = EvalConfig.from_yaml()
        found = evaluate([pick_at(1850.0)], [pick_at(1850.0)], config=config, name="hit")
        missed = evaluate([pick_at(1805.0)], [pick_at(1899.0)], config=config, name="miss")
        row = experiment.Scored(
            threshold=0.9,
            report=found,
            shallow=found,
            deep=missed,
            density=0.1,
            features_per_block=1.0,
            ceiling=CEILING,
        )
        assert row.shallow.headline.f1 > row.deep.headline.f1
        assert row.half_gap == pytest.approx(row.shallow.headline.f1 - row.deep.headline.f1)


class TestTheWriteUpRenders:
    """A 45-minute run must not fail at the last step on a formatting slip.

    The note is one long f-string over a dozen measured values, and it is
    reached only after every block has been fitted - so the cheapest place to
    find a bad field name is here.
    """

    @staticmethod
    def outcome(*, carried: bool) -> Any:  # noqa: ANN401 - the module is imported dynamically
        config = EvalConfig.from_yaml()
        found = evaluate([pick_at(1850.0)], [pick_at(1850.0)], config=config, name="hit")
        rows = tuple(
            experiment.Scored(
                threshold=threshold,
                report=found,
                shallow=found,
                deep=found,
                density=0.1,
                features_per_block=features,
                ceiling=CEILING,
            )
            for threshold, features in ((0.93, float(CEILING)), (0.99, 12.0))
        )
        return experiment.Outcome(
            scored=rows,
            best=rows[1],
            carried=rows[0] if carried else None,
            n_blocks=47,
            n_expert=54,
            boundary_m=1850.0,
            ceiling=CEILING,
            checkpoint=Path("models/stub.pt"),
            generator_density=0.04,
        )

    def test_it_renders_with_the_checkpoint_threshold_in_the_grid(self) -> None:
        body = experiment.note(self.outcome(carried=True))
        assert "in-sample fit" in body
        assert "0.93" in body
        assert "ADR 0003" in body

    def test_it_renders_when_the_grid_missed_the_checkpoint_threshold(self) -> None:
        # `--thresholds` can be given a grid that excludes it, and the write-up
        # has to say so rather than divide by a missing row.
        body = experiment.note(self.outcome(carried=False))
        assert "not among the swept values" in body

    def test_it_names_where_the_fitter_came_off_its_ceiling(self) -> None:
        assert self.outcome(carried=True).escapes_at == "0.99"

    def test_a_fully_saturated_sweep_says_so_rather_than_naming_a_threshold(self) -> None:
        saturated = experiment.Outcome(
            scored=(
                experiment.Scored(
                    threshold=0.5,
                    report=evaluate([], [], config=EvalConfig.from_yaml(), name="stub"),
                    shallow=evaluate([], [], config=EvalConfig.from_yaml(), name="stub"),
                    deep=evaluate([], [], config=EvalConfig.from_yaml(), name="stub"),
                    density=0.26,
                    features_per_block=float(CEILING),
                    ceiling=CEILING,
                ),
            ),
            best=self.outcome(carried=True).best,
            carried=None,
            n_blocks=1,
            n_expert=1,
            boundary_m=1850.0,
            ceiling=CEILING,
            checkpoint=Path("models/stub.pt"),
            generator_density=0.04,
        )
        assert saturated.escapes_at == "nowhere in the swept range"
        assert "nowhere in the swept range" in experiment.note(saturated)


class TestTheFigureDraws:
    """Drawn after every block has been fitted, so a bug here costs the run.

    The log axis is the part that can actually fail: it plots ``1 - threshold``,
    which is zero for a threshold of exactly one and cannot be placed on a log
    scale - and the tick labels are set from the same list, so a mismatch
    between the two raises rather than drawing something wrong.
    """

    def test_it_writes_a_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        target = tmp_path / "sweep.png"
        monkeypatch.setattr(experiment, "FIGURE_PATH", target)
        outcome = TestTheWriteUpRenders.outcome(carried=True)
        assert experiment.figure(outcome) == target
        assert target.stat().st_size > 0

    def test_a_single_threshold_sweep_still_draws(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # `--thresholds 0.99` is a legitimate run and leaves one point per line.
        target = tmp_path / "one.png"
        monkeypatch.setattr(experiment, "FIGURE_PATH", target)
        full = TestTheWriteUpRenders.outcome(carried=True)
        single = dataclasses.replace(full, scored=full.scored[:1], carried=None)
        assert experiment.figure(single) == target
        assert target.stat().st_size > 0
