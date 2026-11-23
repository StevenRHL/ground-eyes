"""Experiment 5's real-data path, which CI can never run (GE-0018).

The run itself needs a 4.8 GB archive that is deliberately not in the
repository, so the pieces are exercised here against small planted strips. The
ones worth pinning down are the ones that would quietly produce a wrong number
rather than an error:

* a block must carry a hole diameter, because without one neither the baseline
  nor the fitter can turn an amplitude into a dip - this is exactly what stops
  experiment 1's real path from running at all;
* picks must be counted only inside the blocks that were actually scored,
  or recall measures how much of the well was visited;
* the gate must say it is not assessable rather than quietly restating itself
  as a comparison between two things that are both baselines.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest
from dipnet.baseline import BaselineConfig
from dipnet.eval import BOREHOLE_FRAME, EvalConfig, EvalReport, evaluate
from dipnet.eval.splits import DepthBlock, Split
from dipnet.fit.ransac import FitConfig
from dipnet.geometry import Plane, sinusoid_depth_m
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick
from dipnet.io.survey import Survey

experiment = importlib.import_module("05_first_real_eval")

WELL = "16A(78)-32"
HOLE_D_M = 0.2159
WIDE_D_M = 0.24
SPACING_M = 0.00254
ROWS = 1200
COLUMNS = 180
TRACE_HALF_WIDTH_M = 0.004
BLOCK = DepthBlock(999.0, 1001.0)
PLANTED = Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0)
FINE_TUNE = (1800.0, 1900.0)
DEPTH_TOLERANCE_M = 0.1
"""How close a fitted pick must land to the planted trace."""


def planted_image(*, diameter_m: float | None = None) -> FmiImage:
    """A flat image with one conductive trace, shaped like the reader's output.

    The diameter defaults to ``None``, which is what `read_fmi` actually
    returns for the processed file: it has six caliper curves and no single
    number, so the reader refuses to invent one.
    """
    depth_m = np.asarray(
        PLANTED.z0_m - 0.5 * ROWS * SPACING_M + np.arange(ROWS) * SPACING_M, dtype=np.float64
    )
    azimuth_deg = np.linspace(0.0, 360.0, COLUMNS, endpoint=False)
    image = np.ones((ROWS, COLUMNS))
    predicted = sinusoid_depth_m(PLANTED, azimuth_deg, HOLE_D_M)
    image[np.abs(depth_m[:, None] - predicted[None, :]) <= TRACE_HALF_WIDTH_M] += 1.0
    return FmiImage(
        image=image,
        depth_m=depth_m,
        azimuth_deg=azimuth_deg,
        pad_mask=np.ones_like(image, dtype=bool),
        azimuth_reference=AzimuthReference.UNKNOWN,
        well=WELL,
        hole_diameter_m=diameter_m,
    )


def caliper_survey(image: FmiImage, diameter_m: float = WIDE_D_M) -> Survey:
    """A vertical hole whose calipers read ``diameter_m`` throughout."""
    return Survey(
        depth_m=np.array(image.md_range_m),
        deviation_deg=np.zeros(2),
        azimuth_deg=np.zeros(2),
        hole_diameter_m=np.full(2, diameter_m),
    )


def pick_at(md_m: float, well: str = WELL) -> Pick:
    return Pick(
        well=well,
        md_m=md_m,
        dip_deg=45.0,
        azimuth_deg=100.0,
        label="Conductive fracture",
        feature_type="conductive_fracture",
    )


class TestBlockStrip:
    def test_the_block_carries_a_hole_diameter_the_reader_did_not_have(self) -> None:
        image = planted_image()
        assert image.hole_diameter_m is None, "the reader leaves this unset on the real file"
        strip = experiment.block_strip(image, caliper_survey(image), BLOCK)
        assert strip.hole_diameter_m == pytest.approx(WIDE_D_M)

    def test_the_diameter_comes_from_the_survey_not_a_default(self) -> None:
        image = planted_image()
        narrow = experiment.block_strip(image, caliper_survey(image, 0.15), BLOCK)
        wide = experiment.block_strip(image, caliper_survey(image, 0.30), BLOCK)
        assert narrow.hole_diameter_m == pytest.approx(0.15)
        assert wide.hole_diameter_m == pytest.approx(0.30)

    def test_the_strip_is_cropped_to_the_block(self) -> None:
        image = planted_image()
        strip = experiment.block_strip(image, caliper_survey(image), BLOCK)
        low, high = strip.md_range_m
        assert low >= BLOCK.md_start_m
        assert high <= BLOCK.md_stop_m


class TestPredictors:
    def test_the_edge_ransac_predictor_finds_the_planted_trace(self) -> None:
        image = planted_image(diameter_m=HOLE_D_M)
        predict = experiment.edge_ransac_predictor(
            BaselineConfig.from_yaml(), FitConfig.from_yaml()
        )
        picks = predict(image, WELL)
        assert picks, "a trace drawn on purpose should be fitted"
        assert min(abs(pick.md_m - PLANTED.z0_m) for pick in picks) < DEPTH_TOLERANCE_M

    def test_the_edge_ransac_predictor_survives_a_strip_with_no_edges(self) -> None:
        flat = planted_image(diameter_m=HOLE_D_M)
        blank = FmiImage(
            image=np.ones_like(flat.image),
            depth_m=flat.depth_m,
            azimuth_deg=flat.azimuth_deg,
            pad_mask=flat.pad_mask,
            azimuth_reference=flat.azimuth_reference,
            well=WELL,
            hole_diameter_m=HOLE_D_M,
        )
        predict = experiment.edge_ransac_predictor(
            BaselineConfig.from_yaml(), FitConfig.from_yaml()
        )
        assert predict(blank, WELL) == []

    def test_the_hough_predictor_returns_picks_for_the_well_it_was_given(self) -> None:
        image = planted_image(diameter_m=HOLE_D_M)
        picks = experiment.hough_predictor(BaselineConfig.from_yaml())(image, WELL)
        assert picks
        assert {pick.well for pick in picks} == {WELL}


class TestExpertPicks:
    def test_only_picks_inside_the_scored_blocks_are_counted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The failure this guards: scoring a sampled run against the whole
        # well counts every unvisited pick as a miss.
        blocks = (DepthBlock(2000.0, 2002.0), DepthBlock(2100.0, 2102.0))
        picks = [pick_at(2000.5), pick_at(2050.0), pick_at(2101.0), pick_at(2500.0)]
        monkeypatch.setattr(experiment, "load_picks", lambda well: picks)
        split = Split(name="test", well=WELL, exclude_md_range_m=FINE_TUNE)
        kept = experiment.expert_picks_in(blocks, split, WELL)
        assert sorted(pick.md_m for pick in kept) == [2000.5, 2101.0]

    def test_a_pick_in_the_withheld_block_is_never_counted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        blocks = (DepthBlock(1850.0, 1852.0),)
        monkeypatch.setattr(experiment, "load_picks", lambda well: [pick_at(1851.0)])
        split = Split(name="test", well=WELL, exclude_md_range_m=FINE_TUNE)
        assert experiment.expert_picks_in(blocks, split, WELL) == []


def make_report(name: str, predicted: list[Pick], expert: list[Pick]) -> EvalReport:
    return evaluate(
        predicted,
        expert,
        config=EvalConfig.from_yaml(),
        name=name,
        frame=BOREHOLE_FRAME,
    )


class TestGate:
    def reports(self) -> dict[str, EvalReport]:
        expert = [pick_at(2000.5), pick_at(2001.0)]
        return {
            "hough": make_report("hough", [pick_at(2000.5)], expert),
            "edge-ransac": make_report("edge-ransac", [pick_at(2001.0)], expert),
        }

    def test_the_gate_is_reported_as_not_assessable(self) -> None:
        reports = self.reports()
        text = experiment._gate_text(reports["hough"], reports["edge-ransac"])
        assert "not assessable" in text
        assert "neither passed nor failed" in text

    def test_the_gate_does_not_claim_a_model_beat_the_baseline(self) -> None:
        # edge-ransac is a fitter on an edge map. If it ever reads as "the
        # model beat Hough", a missing result has become a reported one.
        reports = self.reports()
        text = experiment._gate_text(reports["hough"], reports["edge-ransac"])
        assert "not a learned predictor" in text
        assert "Neither number is the gate" in text

    def test_the_comparison_table_names_both_predictors(self) -> None:
        table = experiment._comparison_table(self.reports())
        assert "`hough`" in table
        assert "`edge-ransac`" in table


class TestScoredRange:
    def test_the_overlap_is_where_both_ranges_reach(self) -> None:
        # The bug this guards: the 16A image starts at 601 m and the pick log
        # at 1681 m, so blocks cut from the image's range alone spend a
        # kilometre where nothing can be matched and every prediction is a
        # false positive by construction.
        assert experiment._overlap((601.0, 3320.0), (1681.5, 3310.2)) == (1681.5, 3310.2)

    def test_the_narrower_end_of_each_side_wins(self) -> None:
        assert experiment._overlap((1000.0, 2000.0), (1500.0, 2500.0)) == (1500.0, 2000.0)

    def test_ranges_that_do_not_meet_are_an_error(self) -> None:
        with pytest.raises(ValueError, match="do not overlap"):
            experiment._overlap((0.0, 100.0), (200.0, 300.0))


class TestRealRun:
    def run(self) -> Any:
        image = planted_image()
        blocks = (DepthBlock(2000.0, 2002.0), DepthBlock(2100.0, 2102.0))
        return experiment.RealRun(
            split=Split(name="test", well=WELL, exclude_md_range_m=FINE_TUNE),
            blocks=blocks,
            blocks_available=100,
            block_height_m=2.0,
            image=image,
            survey=caliper_survey(image),
            expert=[pick_at(2000.5)],
            found={"hough": [], "edge-ransac": []},
            reports={},
        )

    def test_coverage_is_blocks_times_height(self) -> None:
        run = self.run()
        assert run.covered_m == pytest.approx(4.0)
        assert run.available_m == pytest.approx(200.0)

    def test_the_excluded_range_is_the_fine_tune_block(self) -> None:
        assert self.run().excluded == FINE_TUNE

    def test_a_split_with_nothing_excluded_cannot_report_an_exclusion(self) -> None:
        run = self.run()
        open_split = Split(name="cross_well", well="16B(78)-32")
        without = experiment.RealRun(
            split=open_split,
            blocks=run.blocks,
            blocks_available=run.blocks_available,
            block_height_m=run.block_height_m,
            image=run.image,
            survey=run.survey,
            expert=run.expert,
            found=run.found,
            reports=run.reports,
        )
        with pytest.raises(ValueError, match="excludes no range"):
            _ = without.excluded
