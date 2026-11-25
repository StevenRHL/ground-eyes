"""The unlabelled real-FMI path: well 58-32 (GE-0048).

Everything here runs from the committed fixture, so CI exercises the loader
without the 268 MB archive. The two tests that need the real file are skipped
when it is absent, which is the same shape as the rest of the real-data suite.
"""

from __future__ import annotations

import dataclasses

import pytest
from dipnet.eval.domain import DomainConfig, measure
from dipnet.eval.splits import load_splits
from dipnet.io import unlabelled
from dipnet.io.dlis import FmiImage
from dipnet.io.fixtures import load_5832_image_fixture, load_image_fixture
from dipnet.model.data import normalise

BLOCK_HEIGHT_M = 2.0
"""The height `experiments/09_domain_gap.py` measures blocks at."""


@pytest.fixture
def image_5832() -> FmiImage:
    return load_5832_image_fixture()


class TestSplitFileGovernsTheWell:
    def test_58_32_is_listed_as_unlabelled(self) -> None:
        # ADR 0003 decision 3 admits this well by name. The loader asserts it
        # against the frozen file rather than trusting a constant.
        assert load_splits().is_unlabelled(unlabelled.WELL)

    def test_the_cross_well_test_set_is_not_unlabelled(self) -> None:
        # 16B is the held-out well. If it ever appears here, something has
        # quietly turned the cross-well test into training data.
        assert not load_splits().is_unlabelled("16B(78)-32")

    def test_the_name_in_the_file_is_translated_to_the_name_in_the_split_file(self) -> None:
        # 58-32 is the Milford Utah ESW-1 borehole, and its DLIS origin record
        # says `MU-ESW1` while every FORGE page, `configs/data.yaml` and
        # `configs/splits.yaml` say 58-32. Untranslated, the loader's own
        # unlabelled check would reject the well it exists to read.
        as_filed = dataclasses.replace(load_5832_image_fixture(), well=unlabelled.WELL_IN_FILE)
        assert not load_splits().is_unlabelled(as_filed.well)
        assert unlabelled.with_forge_name(as_filed).well == unlabelled.WELL
        assert load_splits().is_unlabelled(unlabelled.with_forge_name(as_filed).well)


class TestTheStripContract:
    def test_a_58_32_strip_has_the_same_shape_contract_as_a_16a_one(
        self, image_5832: FmiImage
    ) -> None:
        other = load_image_fixture()
        assert image_5832.image.ndim == other.image.ndim == 2  # noqa: PLR2004
        assert image_5832.image.shape[1] == other.image.shape[1]
        assert image_5832.image.shape == image_5832.pad_mask.shape
        assert image_5832.depth_m.size == image_5832.image.shape[0]
        assert image_5832.azimuth_deg.size == image_5832.image.shape[1]

    def test_the_pad_mask_marks_gaps_and_is_not_everything(self, image_5832: FmiImage) -> None:
        live = float(image_5832.pad_mask.mean())
        assert 0.0 < live < 1.0

    def test_it_carries_the_forge_name_for_the_well(self, image_5832: FmiImage) -> None:
        assert image_5832.well == unlabelled.WELL

    def test_no_hole_diameter_is_attached(self, image_5832: FmiImage) -> None:
        # Deliberate: nothing unlabelled needs to turn an amplitude into a
        # dip, so the caliper curves are not read. A diameter appearing here
        # would mean someone wired the fitter's path into the pretraining one.
        assert image_5832.hole_diameter_m is None

    def test_it_normalises_the_way_training_strips_do(self, image_5832: FmiImage) -> None:
        values = normalise(image_5832.image, image_5832.pad_mask)
        assert values.shape == image_5832.image.shape
        assert float(values[~image_5832.pad_mask].abs().max()) == 0.0

    def test_the_domain_statistics_read_it(self, image_5832: FmiImage) -> None:
        stats = measure(image_5832, DomainConfig.from_yaml())
        assert stats.live_fraction == pytest.approx(float(image_5832.pad_mask.mean()))


class TestBlocks:
    def test_the_whole_extent_is_cut_with_nothing_withheld(self, image_5832: FmiImage) -> None:
        # Unlike 16A there is no split to exclude and no pick log to intersect
        # with: every depth of this well is unlabelled training data.
        low, high = image_5832.md_range_m
        cut = unlabelled.blocks(image_5832, 1.0)
        assert cut
        assert cut[0].md_start_m >= low
        assert cut[-1].md_stop_m <= high + 1e-9

    def test_blocks_do_not_overlap_and_are_the_asked_for_height(self, image_5832: FmiImage) -> None:
        cut = unlabelled.blocks(image_5832, 1.0)
        for block in cut:
            assert block.height_m == pytest.approx(1.0)
        for earlier, later in zip(cut, cut[1:], strict=False):
            assert later.md_start_m >= earlier.md_stop_m - 1e-9

    def test_a_count_takes_a_subset(self, image_5832: FmiImage) -> None:
        assert len(unlabelled.blocks(image_5832, 1.0, count=2)) <= 2  # noqa: PLR2004

    def test_strips_come_back_as_crops_of_the_image(self, image_5832: FmiImage) -> None:
        cut = unlabelled.strips(image_5832, 1.0)
        assert len(cut) == len(unlabelled.blocks(image_5832, 1.0))
        assert all(strip.well == unlabelled.WELL for strip in cut)
        assert all(strip.image.shape[1] == image_5832.image.shape[1] for strip in cut)


@pytest.mark.skipif(
    unlabelled.image_path() is None,
    reason="58-32 is not downloaded; run `python -m dipnet.io.download --dataset forge-58-32-fmi`",
)
class TestTheRealFile:
    def test_it_reads_and_names_the_forge_well(self) -> None:
        assert unlabelled.read_image().well == unlabelled.WELL

    def test_run_3_holds_the_blocks_the_ticket_counted(self) -> None:
        # 41.76 m at 2 m is 20 blocks. Recorded because GE-0048's whole
        # judgement - enough for the domain table, not enough for pretraining
        # - rests on this number.
        assert len(unlabelled.blocks(unlabelled.read_image(), BLOCK_HEIGHT_M)) == 20  # noqa: PLR2004
