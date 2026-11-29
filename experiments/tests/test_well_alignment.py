"""What experiment 14 lets each well's picks label (GE-0072).

The measurements themselves are `dipnet.eval.alignment` and
`dipnet.eval.azimuth`, tested where they live. What is new here is the rule
that turns their output into a label use, and the rule is what GE-0074 trusts,
so it is pinned on stand-in reports rather than on gigabytes of image.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from dataclasses import dataclass

import numpy as np
import pytest
from dipnet.eval.azimuth import (
    AzimuthConfig,
    AzimuthReport,
    AzimuthSweep,
    ColumnFrame,
    Handedness,
    ImageAxis,
    TraceKernel,
    TraceSweep,
)
from dipnet.io.survey import Survey

experiment = importlib.import_module("14_well_alignment")


@dataclass
class _Depth:
    depth_t: float


def _use(depth_t: float, *, established: bool) -> str:
    axis = ImageAxis(ColumnFrame.HIGHSIDE) if established else None
    return str(experiment.label_use(_Depth(depth_t), axis))


class TestLabelUse:
    def test_established_depth_and_facing_license_full_masks(self) -> None:
        assert _use(35.0, established=True) == experiment.PIXEL

    def test_depth_without_facing_licenses_depth_only(self) -> None:
        assert _use(5.0, established=False) == experiment.DEPTH_ONLY

    @pytest.mark.parametrize("established", [True, False])
    def test_a_failed_depth_gate_labels_nothing_whatever_the_sweep_says(
        self, established: bool
    ) -> None:
        assert _use(1.0, established=established) == experiment.UNUSABLE

    def test_an_unmeasurable_depth_is_a_failure_not_a_pass(self) -> None:
        assert _use(math.nan, established=True) == experiment.UNUSABLE

    def test_the_bar_is_the_one_16a_cleared(self) -> None:
        # GE-0010 passed 16A at t = +3.79; a new well is held to no less.
        assert _use(experiment.MIN_DEPTH_T, established=False) == experiment.DEPTH_ONLY
        assert experiment.MIN_DEPTH_T <= 3.79  # noqa: PLR2004


class TestNames:
    def test_each_well_gets_its_own_section_and_figure(self) -> None:
        names = {experiment.run_name(well) for well in experiment.WELLS}
        figures = {experiment.figure_path(well) for well in experiment.WELLS}
        assert len(names) == len(figures) == len(experiment.WELLS)

    def test_figure_names_are_filesystem_safe(self) -> None:
        for well in experiment.WELLS:
            assert set(experiment.figure_path(well).stem) <= set(
                "abcdefghijklmnopqrstuvwxyz0123456789-"
            )


def _peaked(offsets: np.ndarray, peak: float) -> np.ndarray:
    """A sharp bump at ``peak`` on a slightly negative floor, like a real trace sweep."""
    gap = (offsets - peak + 180.0) % 360.0 - 180.0
    return 0.05 * np.exp(-((gap / 8.0) ** 2)) - 0.005


def _sweep(frame: str, hand: str, kernel: str, peak: int, *, seed: int = 0) -> AzimuthSweep:
    """A sweep whose every pick peaks at offset ``peak``, with a little noise."""
    picks = 40
    offsets = AzimuthConfig.from_yaml().offsets_deg
    rng = np.random.default_rng(seed)
    traces = tuple(
        TraceSweep(
            md_m=100.0 + i,
            feature_type="conductive_fracture",
            contrast=_peaked(offsets, peak) + rng.normal(0, 0.005, offsets.size),
        )
        for i in range(picks)
    )
    return AzimuthSweep(
        frame=ColumnFrame(frame),
        handedness=Handedness(hand),
        kernel=TraceKernel(kernel),
        offsets_deg=offsets,
        traces=traces,
    )


def _survey(bearing: float) -> Survey:
    depth = np.array([0.0, 1000.0])
    return Survey(
        depth_m=depth,
        deviation_deg=np.full(2, 40.0),
        azimuth_deg=np.full(2, 100.0),
        hole_diameter_m=np.full(2, 0.2),
        relative_bearing_deg=np.full(2, bearing),
    )


class TestEstablish:
    def test_paired_t_is_large_when_one_axis_sits_on_every_peak(self) -> None:
        right = _sweep("highside", "clockwise", "boxcar", 10, seed=1)
        wrong = _sweep("north", "clockwise", "boxcar", 100, seed=2)
        # Both read at their own peak, so the difference is only noise...
        assert abs(experiment.paired_t(right, wrong)) < 5  # noqa: PLR2004
        # ...unless the rival's best is genuinely lower everywhere.
        weaker = dataclasses.replace(
            wrong,
            traces=tuple(dataclasses.replace(t, contrast=t.contrast * 0.3) for t in wrong.traces),
        )
        assert experiment.paired_t(right, weaker) > 5  # noqa: PLR2004

    def test_tool_and_highside_are_one_axis_when_the_bearing_is_the_offset(self) -> None:
        survey = _survey(bearing=330.0)
        highside = _sweep("highside", "clockwise", "boxcar", 1)
        tool = _sweep("tool", "clockwise", "boxcar", 31)  # 330 + 31 = 361 = highside + 1
        assert experiment.equivalent_share(highside, tool, survey) == 1.0

    def test_a_different_offset_is_not_the_same_axis(self) -> None:
        survey = _survey(bearing=330.0)
        highside = _sweep("highside", "clockwise", "boxcar", 1)
        tool = _sweep("tool", "clockwise", "boxcar", 120)
        assert experiment.equivalent_share(highside, tool, survey) == 0.0

    def test_strong_agreeing_evidence_establishes_the_axis(self) -> None:
        config = AzimuthConfig.from_yaml()
        report = AzimuthReport(
            well="w",
            sweeps=(
                _sweep("highside", "clockwise", "boxcar", 1, seed=1),
                _sweep("highside", "clockwise", "matched", 2, seed=2),
                # The same axis in the tool frame, under both kernels, as on 16B.
                _sweep("tool", "clockwise", "boxcar", 31, seed=3),
                _sweep("tool", "clockwise", "matched", 31, seed=4),
            ),
            config=config,
        )
        est = experiment.establish(report, _survey(bearing=330.0))
        assert est.kernels_agree
        assert est.handedness_clear
        assert est.rivals_ruled_out
        assert est.axis is not None
        assert est.axis.frame is ColumnFrame.HIGHSIDE or est.axis.frame is ColumnFrame.TOOL

    def test_kernels_that_disagree_establish_nothing(self) -> None:
        report = AzimuthReport(
            well="w",
            sweeps=(
                _sweep("highside", "clockwise", "boxcar", 1, seed=1),
                _sweep("highside", "clockwise", "matched", 90, seed=2),
            ),
            config=AzimuthConfig.from_yaml(),
        )
        est = experiment.establish(report, _survey(bearing=330.0))
        assert not est.kernels_agree
        assert est.axis is None
