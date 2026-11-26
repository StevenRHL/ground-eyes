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
from dipnet.eval.splits import DepthBlock, Split, overlap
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

    def test_the_gate_is_not_assessable_without_a_model(self) -> None:
        reports = self.reports()
        text = experiment._gate_text(reports["hough"], reports["edge-ransac"], None)
        assert "not assessable" in text
        assert "neither passed nor failed" in text

    def test_the_gate_does_not_claim_a_model_beat_the_baseline(self) -> None:
        # edge-ransac is a fitter on an edge map. If it ever reads as "the
        # model beat Hough", a missing result has become a reported one.
        reports = self.reports()
        text = experiment._gate_text(reports["hough"], reports["edge-ransac"], None)
        assert "not a learned predictor" in text
        assert "turn a missing result into a reported one" in text

    def test_a_model_row_reports_the_two_halves_separately(self) -> None:
        # MVP.md section 10 gates Phase 4 on pick F1 *and* orientation error.
        # Averaging them into one verdict would let a pick-F1 win carry an
        # orientation half that GE-0026 established cannot be assessed on 16A.
        reports = self.reports()
        expert = [pick_at(2000.5), pick_at(2001.0)]
        model = make_report("model", [pick_at(2000.5), pick_at(2001.0)], expert)

        text = experiment._gate_text(reports["hough"], reports["edge-ransac"], model)

        assert "pick half" in text
        assert "orientation half" in text
        assert "beats" in text
        # The claim the row must never make on its own numbers.
        assert "not a claim that DipNet works" in text
        # And edge-ransac still stays out of the gate either way.
        assert "not a learned predictor" in text
        assert "Neither is the gate" in text

    def test_an_orientation_at_chance_cannot_clear_its_half_of_the_gate(self) -> None:
        # Planted picks carry no orientation signal, so both rows sit at the
        # isotropic null - the state GE-0026 left 16A in permanently.
        reports = self.reports()
        expert = [pick_at(2000.5), pick_at(2001.0)]
        model = make_report("model", [pick_at(2000.5), pick_at(2001.0)], expert)

        assert experiment._at_chance(model) == (
            abs(model.orientation.median_deg - experiment.ISOTROPIC_MEDIAN_DEG)
            < experiment.CHANCE_MARGIN_DEG
        )
        if experiment._at_chance(model) and experiment._at_chance(reports["hough"]):
            text = experiment._gate_text(reports["hough"], reports["edge-ransac"], model)
            assert "cannot be cleared on 16A" in text
            assert "GE-0021" in text

    def test_the_comparison_table_names_every_predictor(self) -> None:
        reports = self.reports()
        expert = [pick_at(2000.5), pick_at(2001.0)]
        reports["model"] = make_report("model", [pick_at(2000.5)], expert)

        table = experiment._comparison_table(reports)

        assert "`hough`" in table
        assert "`edge-ransac`" in table
        assert "`model`" in table


class TestScoredRange:
    def test_the_overlap_is_where_both_ranges_reach(self) -> None:
        # The bug this guards: the 16A image starts at 601 m and the pick log
        # at 1681 m, so blocks cut from the image's range alone spend a
        # kilometre where nothing can be matched and every prediction is a
        # false positive by construction.
        assert overlap((601.0, 3320.0), (1681.5, 3310.2)) == (1681.5, 3310.2)

    def test_the_narrower_end_of_each_side_wins(self) -> None:
        assert overlap((1000.0, 2000.0), (1500.0, 2500.0)) == (1500.0, 2000.0)

    def test_ranges_that_do_not_meet_are_an_error(self) -> None:
        with pytest.raises(ValueError, match="do not overlap"):
            overlap((0.0, 100.0), (200.0, 300.0))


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


CARRIED_THRESHOLD = 0.93
"""What a GE-0031 checkpoint stores: swept against held-out *synthetic* strips."""

REAL_THRESHOLD = 0.9995
"""What `configs/predict.yaml` fits on real rock. Deliberately different above."""


class StubPrediction:
    """A forward pass's output, with the planted trace as its probabilities.

    Built rather than run: the point of these tests is which threshold the mask
    is cut at and whether the fitter is handed the class mask it expects, and a
    real network would make both harder to see rather than easier.
    """

    def __init__(self, image: FmiImage) -> None:
        predicted = sinusoid_depth_m(PLANTED, image.azimuth_deg, HOLE_D_M)
        on_trace = np.abs(image.depth_m[:, None] - predicted[None, :]) <= TRACE_HALF_WIDTH_M
        # Just above the real-domain cut on the trace, just below it off it, so
        # a mask cut anywhere in between separates them and a mask cut at the
        # carried threshold would mark the whole strip.
        self.probabilities = np.where(on_trace, 0.99999, 0.95)
        self.live = np.ones_like(self.probabilities, dtype=bool)
        self.cut_at: list[float] = []

    def mask_at(self, threshold: float) -> Any:
        self.cut_at.append(threshold)
        marked = self.probabilities >= threshold
        return np.where(marked, 2, 0).astype(np.int16)


class TestTheModelPredictor:
    def stub(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        """Replace the forward pass, keeping the prediction each strip produced."""
        seen: dict[str, Any] = {}

        def fake_predict(network: Any, image: FmiImage) -> StubPrediction:
            prediction = StubPrediction(image)
            seen["prediction"] = prediction
            return prediction

        monkeypatch.setattr(experiment, "predict", fake_predict)
        return seen

    def test_it_cuts_the_mask_at_the_threshold_it_was_given(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # GE-0033: reading a checkpoint at its carried synthetic threshold on
        # real rock scored pick F1 0.054 against 0.273 at the real-domain one.
        # The two differ here, so which one reached the mask is visible.
        seen = self.stub(monkeypatch)
        predict = experiment.model_predictor(None, FitConfig.from_yaml(), threshold=REAL_THRESHOLD)

        predict(planted_image(diameter_m=HOLE_D_M), WELL)

        assert seen["prediction"].cut_at == [REAL_THRESHOLD]
        assert CARRIED_THRESHOLD not in seen["prediction"].cut_at

    def test_it_fits_the_planted_trace_through_the_fitter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.stub(monkeypatch)
        predict = experiment.model_predictor(None, FitConfig.from_yaml(), threshold=REAL_THRESHOLD)

        picks = predict(planted_image(diameter_m=HOLE_D_M), WELL)

        assert picks, "a trace drawn on purpose should be fitted"
        assert min(abs(pick.md_m - PLANTED.z0_m) for pick in picks) < DEPTH_TOLERANCE_M
        assert {pick.well for pick in picks} == {WELL}


class TestWhichThresholdARealRunReads:
    def test_the_stored_real_domain_value_beats_the_checkpoints_own(self) -> None:
        threshold, source = experiment.real_domain_threshold(CARRIED_THRESHOLD)

        assert threshold == REAL_THRESHOLD
        assert threshold != CARRIED_THRESHOLD
        assert "configs/predict.yaml" in source

    def test_it_falls_back_to_the_checkpoints_own_when_none_is_stored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # `configs/predict.yaml` stores `null` for a domain it has not fitted,
        # and a run must then say it used the checkpoint's value rather than
        # silently inventing one.
        monkeypatch.setattr(
            experiment.Thresholds,
            "for_domain",
            lambda self, domain: None,  # noqa: ARG005
        )

        threshold, source = experiment.real_domain_threshold(CARRIED_THRESHOLD)

        assert threshold == CARRIED_THRESHOLD
        assert "checkpoint" in source


class TestTheModelRowIsOptional:
    def test_run_blocks_reports_how_many_blocks_it_read(self) -> None:
        # The divisor for features-per-block, which is what GE-0038 is about:
        # a block with no live samples is skipped and must not be counted.
        image = planted_image(diameter_m=HOLE_D_M)
        survey = caliper_survey(image)
        blocks = (BLOCK,)

        found, read = experiment.run_blocks(
            image,
            survey,
            blocks,
            {
                "edge-ransac": experiment.edge_ransac_predictor(
                    BaselineConfig.from_yaml(), FitConfig.from_yaml()
                )
            },
            WELL,
        )

        assert read == len(blocks)
        assert set(found) == {"edge-ransac"}

    def test_a_run_without_a_model_says_the_gap_is_not_measured(self) -> None:
        # `models/` is gitignored, so this is the state of a fresh clone: the
        # write-up must not claim a sim-to-real number it does not have.
        run = TestRealRun().run()
        reports = {name: make_report(name, [], run.expert) for name in ("hough", "edge-ransac")}
        without = experiment.RealRun(
            split=run.split,
            blocks=run.blocks,
            blocks_available=run.blocks_available,
            block_height_m=run.block_height_m,
            image=run.image,
            survey=run.survey,
            expert=run.expert,
            found=run.found,
            reports=reports,
            model=None,
        )

        body = experiment.note(without)

        assert "not measured" in body
        with pytest.raises(ValueError, match="no checkpoint was scored"):
            experiment.model_note(without)
