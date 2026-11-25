"""Which real blocks exist, and which of them a fitted value may come from.

The leakage rule attaches to the population a block carries, so these tests
are about the names and the reachability rather than about the pixels:
`dipnet.synth.fit.targets_from` refuses anything outside the fittable set, and
`fittable_blocks` must not be able to produce a test block in the first place.
Two guards for one rule, because ADR 0003 decision 3 calls a generator fitted
on the test well "more dangerous than training on the test set directly".
"""

from __future__ import annotations

import inspect

import pytest
from dipnet.eval.populations import (
    BLOCK_HEIGHT_M,
    FINE_TUNE,
    TEST,
    UNLABELLED_58_32,
    RealBlock,
    fittable_blocks,
    unlabelled_58_32_blocks,
)
from dipnet.eval.splits import DepthBlock, load_splits
from dipnet.io import unlabelled
from dipnet.io.forge import ForgeDataError
from dipnet.synth.fit import FITTABLE_POPULATIONS


class TestThePopulationNames:
    def test_the_fittable_names_are_exactly_what_the_fit_accepts(self) -> None:
        # Two modules have to agree on these strings or the guard is decorative.
        assert {FINE_TUNE, UNLABELLED_58_32} == set(FITTABLE_POPULATIONS)

    def test_the_test_population_is_not_fittable(self) -> None:
        assert TEST not in FITTABLE_POPULATIONS

    def test_the_58_32_name_is_built_from_the_loader_not_typed(self) -> None:
        # So renaming the well in one place cannot silently create a
        # population name the fit no longer recognises.
        assert UNLABELLED_58_32.endswith(unlabelled.WELL)


class TestFittableBlocksCannotReachTheTestWell:
    def test_it_yields_only_fittable_populations(self) -> None:
        source = inspect.getsource(fittable_blocks)
        assert "fine_tune_blocks" in source
        assert "unlabelled_58_32" in source
        assert "test_primary" not in source

    def test_the_fine_tune_split_is_the_reserved_interval(self) -> None:
        # If this ever stopped being an include-range the fit would silently
        # widen to the rest of the well.
        split = load_splits().fine_tune
        assert split.include_md_range_m == (1800.0, 1900.0)
        assert not split.holds(1799.0)
        assert not split.holds(1900.0)
        assert split.holds(1850.0)

    def test_a_test_depth_is_outside_the_fine_tune_split(self) -> None:
        split = load_splits().fine_tune
        for depth in (1700.0, 2500.0, 3300.0):
            assert not split.holds(depth)


class TestUnlabelled5832Blocks:
    def test_every_block_carries_the_58_32_population(self) -> None:
        rows = list(unlabelled_58_32_blocks())
        if not rows:  # not downloaded; the loader says so and yields nothing
            return
        assert {row.population for row in rows} == {UNLABELLED_58_32}

    def test_blocks_and_strips_stay_paired(self) -> None:
        rows = list(unlabelled_58_32_blocks())
        if not rows:
            return
        for row in rows:
            assert isinstance(row, RealBlock)
            assert isinstance(row.block, DepthBlock)
            low, high = row.strip.md_range_m
            assert row.block.md_start_m <= low <= high <= row.block.md_stop_m + 1e-6

    def test_a_count_caps_the_blocks(self) -> None:
        rows = list(unlabelled_58_32_blocks(count=3))
        if not rows:
            return
        assert len(rows) <= 3  # noqa: PLR2004

    def test_an_absent_well_yields_nothing_rather_than_raising(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The state GE-0035 ran in. A caller that cannot proceed without the
        # well should say so itself.
        def missing() -> None:
            raise ForgeDataError("not unpacked")

        monkeypatch.setattr(unlabelled, "read_image", missing)
        assert list(unlabelled_58_32_blocks()) == []


class TestTheBlockHeight:
    def test_it_is_the_height_the_statistics_were_measured_at(self) -> None:
        # GE-0048's recorded table is 2 m blocks. A different height here would
        # make the fit's targets and the published row different measurements.
        assert BLOCK_HEIGHT_M == 2.0  # noqa: PLR2004
