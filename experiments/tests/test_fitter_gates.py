"""Experiment 13's guard rails: the gates must be chosen without seeing a test depth (GE-0038).

The run itself needs the 4.8 GB archive that is deliberately not in the
repository and a trained checkpoint that `models/` does not carry, so what is
pinned here is the part that would produce a *wrong number rather than an
error*: a gate fitted on the test well would be leakage and would look exactly
like a legitimate result, and a sweep that quietly changed a gate it was not
sweeping would attribute one value's effect to another.

The leakage test reads the committed `configs/splits.yaml` rather than a planted
split, because the claim being protected is about that file's fine-tune block
and not about an example.
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dipnet.eval import BOREHOLE_FRAME, EvalConfig, EvalReport, evaluate
from dipnet.eval.splits import load_splits
from dipnet.fit.ransac import FitConfig
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick

experiment = importlib.import_module("13_fitter_gates")
experiment8 = importlib.import_module("08_real_threshold")

WELL = "16A(78)-32"
HOLE_D_M = 0.2159
COLUMNS = 36
COARSE_SPACING_M = 0.1
PICK_SPACING_M = 1.0
"""Metres between planted picks: far wider than any tolerance in `configs/eval.yaml`.

So a predicted pick matches the expert pick it was drawn from and no other, and
a report's precision and recall are whatever the test asked for.
"""

OUTSIDE_M = 200.0
"""How far past each end of the fine-tune interval the stand-in image reaches."""

STEEPER_DIP_DEG = 88.0
"""The ceiling `configs/fit.yaml` measured as better on synthetic and refused."""

COMMITTED_CAP = 40
"""The `max_features` in `configs/fit.yaml`, which every finding is stated against."""

ARBITRARY_CAP = 7
"""A cap no sweep uses, so a test that sets it cannot pass by coincidence."""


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
    """An image covering ``[start_m, stop_m)``, sampled coarsely.

    Nothing here crops a strip - `fitted_blocks` reads only the image's depth
    range - so a coarse image covers hundreds of metres in a few thousand rows.
    """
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


def report_with(name: str, *, matched: int, expert_total: int) -> EvalReport:
    """A report whose recall is ``matched / expert_total`` at precision 1."""
    expert = [pick_at(2000.0 + index * PICK_SPACING_M) for index in range(expert_total)]
    return evaluate(
        expert[:matched],
        expert,
        config=EvalConfig.from_yaml(),
        name=name,
        frame=BOREHOLE_FRAME,
    )


EXPERT_TOTAL = 8
"""Planted expert picks behind every stand-in report, so recall is ``matched / 8``."""

DEFAULT_MIN_INLIERS = 60
"""`configs/fit.yaml`'s value, used where a test is not about that gate."""

PLENTY_LEFT_OVER = 500.0
"""Unexplained pixels a block: comfortably more than a fit needs, so the mask did
not run out. Tests about that exit override it."""


def scored(
    *,
    cap: int,
    dip: float = experiment.COMMITTED_DIP_DEG,
    matched: int = 4,
    features_per_block: float = 3.0,
    plateau: float = 3.0,
) -> Any:
    """One `Scored` row, with only the field a test cares about spelled out."""
    report = report_with(f"cap{cap}-dip{dip:g}", matched=matched, expert_total=EXPERT_TOTAL)
    return experiment.Scored(
        gate=experiment.Gate(cap, dip),
        report=report,
        shallow=report,
        deep=report,
        features_per_block=features_per_block,
        leftover_per_block=PLENTY_LEFT_OVER,
        min_inliers=DEFAULT_MIN_INLIERS,
        plateau_features=plateau,
        min_azimuth_span_deg=120.0,
    )


class TestTheSweepCannotSeeATestDepth:
    def test_every_fitted_block_lies_inside_the_fine_tune_interval(self) -> None:
        # The criterion this experiment exists under. It reads its blocks
        # through experiment 8's `fitted_blocks` on the `fine_tune` split, so a
        # value chosen here cannot have seen the depths it will be scored on.
        fine_tune = load_splits().fine_tune
        assert fine_tune.include_md_range_m is not None
        low, high = fine_tune.include_md_range_m
        image = coarse_image(start_m=low - OUTSIDE_M, stop_m=high + OUTSIDE_M)
        picks = [pick_at(low + 1.0), pick_at(high - 1.0), pick_at(low - 50.0)]

        blocks = experiment8.fitted_blocks(image, fine_tune, picks, count=None)

        assert blocks
        for block in blocks:
            assert block.md_start_m >= low
            assert block.md_stop_m <= high

    def test_the_fine_tune_interval_does_not_overlap_the_test_split(self) -> None:
        # The property that makes the block above safe to fit on at all: were
        # the two to overlap, a gate fitted here would be fitted on a depth the
        # headline rows are scored on.
        splits = load_splits()
        fine_tune = splits.fine_tune
        assert fine_tune.include_md_range_m is not None
        low, high = fine_tune.include_md_range_m
        excluded = splits.named("test").exclude_md_range_m

        assert excluded is not None
        assert excluded[0] <= low
        assert high <= excluded[1]


class TestTheSweptGatesChangeNothingElse:
    def test_applying_a_gate_leaves_every_other_setting_alone(self) -> None:
        # Otherwise a sweep attributes one value's effect to another.
        base = FitConfig.from_yaml()
        applied = experiment.Gate(ARBITRARY_CAP, STEEPER_DIP_DEG).applied(base)

        assert applied.max_features == ARBITRARY_CAP
        assert applied.max_dip_deg == STEEPER_DIP_DEG
        untouched = [
            field.name
            for field in dataclasses.fields(base)
            if field.name not in {"max_features", "max_dip_deg"}
        ]
        assert untouched
        for name in untouched:
            assert getattr(applied, name) == getattr(base, name)


class TestWhatStoppedTheFitter:
    def test_reaching_the_ceiling_names_the_cap(self) -> None:
        row = scored(cap=COMMITTED_CAP, features_per_block=float(COMMITTED_CAP))
        assert row.saturated
        assert "max_features" in row.binding_gate

    def test_running_out_of_mask_names_min_inliers(self) -> None:
        # Under the ceiling with fewer unexplained pixels than a fit needs.
        row = dataclasses.replace(
            scored(cap=COMMITTED_CAP, features_per_block=3.0),
            leftover_per_block=DEFAULT_MIN_INLIERS - 50.0,
        )
        assert not row.saturated
        assert "min_inliers" in row.binding_gate

    def test_pixels_left_over_names_the_quality_gates(self) -> None:
        # Under the ceiling with pixels to spare, so a gate refused them.
        row = scored(cap=COMMITTED_CAP, features_per_block=3.0)
        assert row.leftover_per_block > row.min_inliers
        assert not row.saturated
        assert "min_azimuth_span_deg" in row.binding_gate

    def test_a_count_just_under_the_ceiling_still_counts_as_saturated(self) -> None:
        # A mean over blocks lands fractionally short of the cap when one block
        # held fewer pixels, which is saturation and not a count.
        assert scored(cap=COMMITTED_CAP, features_per_block=COMMITTED_CAP - 0.2).saturated


PLATEAU = 3.2
"""Features a block an unconstrained fitter reports, as the stand-in sweeps see it."""

REAL_THRESHOLD = 0.9995
"""`configs/predict.yaml`'s real-domain cut, which a real run reads a checkpoint at."""


class TestChoosing:
    def test_the_smallest_cap_that_costs_nothing_wins(self) -> None:
        # Not the best F1. A cap below the plateau is discarding candidates the
        # fitter found; at or above it every setting is measurement-identical,
        # so the smallest such cap is the one that states what a block holds.
        binding = scored(cap=5, features_per_block=2.3, plateau=PLATEAU)
        free = scored(cap=20, features_per_block=PLATEAU, plateau=PLATEAU)
        roomier = scored(cap=200, features_per_block=PLATEAU, plateau=PLATEAU)

        assert experiment.choose((binding, free, roomier)) is free

    def test_a_higher_f1_below_the_plateau_does_not_win(self) -> None:
        # The finding this rule exists for: the sweep's F1 spread is smaller
        # than one matched pick, so a better-scoring binding cap is noise.
        binding = scored(cap=5, matched=7, features_per_block=2.3, plateau=PLATEAU)
        free = scored(cap=20, matched=4, features_per_block=PLATEAU, plateau=PLATEAU)

        assert binding.report.headline.f1 > free.report.headline.f1
        assert experiment.choose((binding, free)) is free

    def test_a_sweep_that_never_reached_the_plateau_takes_its_largest_cap(self) -> None:
        # Every cap constraining means the sweep stopped too low to answer the
        # question; the largest is then the best information it has.
        low = scored(cap=5, features_per_block=2.3, plateau=PLATEAU)
        high = scored(cap=10, features_per_block=3.0, plateau=PLATEAU)

        assert experiment.choose((low, high)) is high

    def test_binding_is_measured_against_the_plateau_not_the_ceiling(self) -> None:
        # A mean sits below a small cap as soon as one block holds few pixels,
        # so `saturated` alone would call a binding cap free.
        row = scored(cap=5, features_per_block=2.3, plateau=PLATEAU)
        assert not row.saturated
        assert row.binds


class TestTheWriteUpRenders:
    def outcome(self, *, committed_binds: bool) -> Any:
        """A stand-in sweep, with the committed cap either costing features or not.

        Those are the two branches the write-up has to get right: a cap that
        costs the fitter candidates has to move, and one that costs nothing has
        to stay with its justification replaced by the measurement.
        """
        committed_count = PLATEAU - 1.0 if committed_binds else PLATEAU
        rows = tuple(
            scored(
                cap=cap,
                dip=dip,
                matched=matched,
                features_per_block=count,
                plateau=PLATEAU,
            )
            for cap, dip, matched, count in (
                (5, experiment.COMMITTED_DIP_DEG, 6, PLATEAU - 1.0),
                (COMMITTED_CAP, experiment.COMMITTED_DIP_DEG, 4, committed_count),
                (200, experiment.COMMITTED_DIP_DEG, 4, PLATEAU),
                (5, STEEPER_DIP_DEG, 6, PLATEAU - 1.0),
                (COMMITTED_CAP, STEEPER_DIP_DEG, 4, committed_count),
                (200, STEEPER_DIP_DEG, 4, PLATEAU),
            )
        )
        at_committed_dip = tuple(
            row for row in rows if row.gate.max_dip_deg == experiment.COMMITTED_DIP_DEG
        )
        chosen = experiment.choose(at_committed_dip)
        committed = next(row for row in at_committed_dip if row.gate.max_features == COMMITTED_CAP)
        steeper = next(
            row
            for row in rows
            if row.gate.max_features == chosen.gate.max_features
            and row.gate.max_dip_deg == STEEPER_DIP_DEG
        )
        return experiment.Outcome(
            scored=rows,
            chosen=chosen,
            committed=committed,
            steeper=steeper,
            density=0.0066,
            threshold=REAL_THRESHOLD,
            threshold_source="configs/predict.yaml's real-domain value",
            checkpoint=Path("models/dipnet-synthetic.pt"),
            n_blocks=47,
            n_expert=53,
            boundary_m=1848.0,
            synthetic={"committed (cap 40, dip 85)": committed.report},
        )

    def test_the_note_names_every_table_and_the_operating_point(self) -> None:
        body = experiment.note(self.outcome(committed_binds=False))

        assert str(REAL_THRESHOLD) in body
        assert "configs/predict.yaml's real-domain value" in body
        assert "dipnet-synthetic.pt" in body
        # Each table is present, so a row never lands without its stability.
        assert "| max_features | max_dip_deg |" in body
        assert "F1 shallow" in body
        assert "Split-half stability" in body
        assert "generator's exact mask" in body
        # The caveats that must travel with any real-16A number.
        assert "GE-0026" in body
        assert "under the other" in body

    def test_a_cap_that_costs_nothing_stays_with_its_justification_replaced(self) -> None:
        body = experiment.note(self.outcome(committed_binds=False))

        assert f"stays at {COMMITTED_CAP}" in body
        assert "Most features read off one strip" in body

    def test_a_cap_that_costs_features_moves(self) -> None:
        body = experiment.note(self.outcome(committed_binds=True))

        assert f"moves from {COMMITTED_CAP} to" in body
        assert "discarding candidates" in body

    def test_the_note_refuses_to_choose_on_a_difference_under_one_pick(self) -> None:
        # The result the decision rule rests on, so it has to be stated.
        body = experiment.note(self.outcome(committed_binds=False))

        assert "cannot be chosen on F1" in body
        assert "single extra" in body


class TestTheFigureDraws:
    def test_it_writes_a_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        target = tmp_path / "fitter-gates.png"
        monkeypatch.setattr(experiment, "FIGURE_PATH", target)
        outcome = TestTheWriteUpRenders().outcome(committed_binds=False)

        assert experiment.figure(outcome) == target
        assert target.stat().st_size > 0
