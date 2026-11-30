"""Experiment 17's guard rails (GE-0076): where the map may be fitted, and how it is read."""

from __future__ import annotations

import importlib

import pytest
from dipnet.eval.splits import DepthBlock
from dipnet.io.picks import WELL_5832
from dipnet.model.finetune import FinetuneConfig

experiment = importlib.import_module("17_recalibrate")


class TestFittingBlocks:
    def test_every_fitting_block_is_inside_58_32_validation(self) -> None:
        interval = FinetuneConfig.from_yaml().validation_m[WELL_5832]
        blocks = experiment.validation_blocks(interval)
        assert blocks
        assert all(interval[0] <= b.md_start_m and b.md_stop_m <= interval[1] for b in blocks)
        experiment.assert_inside(blocks, interval)

    def test_a_block_outside_the_interval_is_refused(self) -> None:
        with pytest.raises(ValueError, match="outside the validation interval"):
            experiment.assert_inside((DepthBlock(2300.0, 2310.0),), (2150.0, 2307.0))

    def test_the_validation_interval_never_reaches_a_scored_well(self) -> None:
        # The map is fitted on 58-32 alone; 16A and 16B are scored wells.
        assert set(FinetuneConfig.from_yaml().validation_m) == {WELL_5832}


class TestNaming:
    def test_rows_are_17_and_name_16b(self) -> None:
        for name in (experiment.ROW_RAW, experiment.ROW_CALIBRATED):
            assert name.startswith("17-")
            assert name.endswith("-16b")

    def test_the_verdict_follows_the_numbers(self) -> None:
        assert "lowers" in experiment.verdict(0.39, 0.05)
        assert "does not help" in experiment.verdict(0.05, 0.39)
