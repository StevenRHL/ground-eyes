"""Tests for the split reader (GE-0018).

The split file decides which depths a number may be reported from, so the
tests that matter are the ones about leakage: a block must never straddle the
withheld interval, a pick inside it must never be scored, and shortening a run
must not quietly turn the test set into its shallowest part.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from dipnet.eval.splits import DEFAULT_SPLITS_PATH, DepthBlock, Split, load_splits
from dipnet.io.picks import Pick

WELL = "16A(78)-32"
FINE_TUNE = (1800.0, 1900.0)
LOGGED = (1681.5, 3310.2)
BLOCK_M = 2.0
EXPECTED_SAMPLE = 40


def pick_at(md_m: float, well: str = WELL) -> Pick:
    return Pick(
        well=well,
        md_m=md_m,
        dip_deg=45.0,
        azimuth_deg=100.0,
        label="Conductive fracture",
        feature_type="conductive_fracture",
    )


def make_test_split() -> Split:
    return Split(name="test", well=WELL, exclude_md_range_m=FINE_TUNE)


class TestDepthBlock:
    def test_a_block_is_half_open(self) -> None:
        block = DepthBlock(100.0, 102.0)
        assert block.holds(100.0)
        assert block.holds(101.999)
        assert not block.holds(102.0)

    def test_height_and_centre(self) -> None:
        block = DepthBlock(100.0, 102.0)
        assert block.height_m == pytest.approx(2.0)
        assert block.centre_m == pytest.approx(101.0)

    def test_a_block_with_no_height_is_refused(self) -> None:
        with pytest.raises(ValueError, match="positive height"):
            DepthBlock(100.0, 100.0)


class TestSplitMembership:
    def test_the_withheld_range_is_not_in_the_test_split(self) -> None:
        split = make_test_split()
        assert split.holds(1799.9)
        assert not split.holds(1800.0)
        assert not split.holds(1899.9)
        assert split.holds(1900.0)

    def test_an_included_range_is_the_whole_split(self) -> None:
        fine = Split(name="fine_tune", well=WELL, include_md_range_m=FINE_TUNE)
        assert fine.holds(1850.0)
        assert not fine.holds(1799.9)
        assert not fine.holds(1900.0)

    def test_the_test_and_fine_tune_splits_do_not_overlap(self) -> None:
        # The property the whole file exists for.
        splits = load_splits()
        for depth in (1700.0, 1799.9, 1800.0, 1850.0, 1899.9, 1900.0, 3000.0):
            assert not (splits.test_primary.holds(depth) and splits.fine_tune.holds(depth))

    def test_a_split_with_no_bounds_takes_the_whole_well(self) -> None:
        assert Split(name="cross_well", well="16B(78)-32").holds(2500.0)

    def test_picks_from_another_well_are_not_in_the_split(self) -> None:
        split = make_test_split()
        picks = [pick_at(2000.0), pick_at(2000.0, well="16B(78)-32"), pick_at(1850.0)]
        kept = split.picks(picks)
        assert [pick.md_m for pick in kept] == [2000.0]


class TestLoggedRange:
    def test_it_is_the_span_of_the_splits_own_picks(self) -> None:
        split = make_test_split()
        picks = [pick_at(2000.0), pick_at(2500.0), pick_at(3000.0)]
        assert split.logged_md_range_m(picks) == (2000.0, 3000.0)

    def test_picks_outside_the_split_do_not_widen_it(self) -> None:
        # A pick in the withheld block must not stretch the scored interval.
        split = make_test_split()
        picks = [pick_at(1850.0), pick_at(2000.0), pick_at(2500.0)]
        assert split.logged_md_range_m(picks) == (2000.0, 2500.0)

    def test_another_wells_picks_do_not_widen_it(self) -> None:
        split = make_test_split()
        picks = [pick_at(2000.0), pick_at(100.0, well="16B(78)-32")]
        assert split.logged_md_range_m(picks) == (2000.0, 2000.0)

    def test_a_split_with_no_picks_is_an_error_not_an_empty_range(self) -> None:
        with pytest.raises(ValueError, match="holds no picks"):
            make_test_split().logged_md_range_m([])


class TestBlocks:
    def test_no_block_straddles_the_withheld_range(self) -> None:
        # A block overlapping the fine-tune interval would score predictions
        # made partly on data a later model will have trained on.
        for block in make_test_split().blocks(LOGGED, BLOCK_M):
            assert not (block.md_start_m < FINE_TUNE[1] and block.md_stop_m > FINE_TUNE[0])

    def test_every_block_lies_inside_the_split(self) -> None:
        split = make_test_split()
        for block in split.blocks(LOGGED, BLOCK_M):
            assert split.holds(block.md_start_m)
            assert split.holds(block.md_stop_m - 1e-9)

    def test_blocks_all_have_the_asked_for_height(self) -> None:
        for block in make_test_split().blocks(LOGGED, BLOCK_M):
            assert block.height_m == pytest.approx(BLOCK_M)

    def test_a_sample_spans_the_whole_interval(self) -> None:
        # Taking the first n blocks instead would make a shortened run a test
        # of the shallowest 80 m of the well.
        split = make_test_split()
        every = split.blocks(LOGGED, BLOCK_M)
        sample = split.blocks(LOGGED, BLOCK_M, count=EXPECTED_SAMPLE)
        assert len(sample) == EXPECTED_SAMPLE
        assert sample[0] == every[0]
        assert sample[-1] == every[-1]

    def test_a_sample_is_deterministic(self) -> None:
        split = make_test_split()
        first = split.blocks(LOGGED, BLOCK_M, count=25)
        second = split.blocks(LOGGED, BLOCK_M, count=25)
        assert first == second

    def test_a_sample_is_a_subset_in_depth_order(self) -> None:
        split = make_test_split()
        sample = split.blocks(LOGGED, BLOCK_M, count=30)
        depths = [block.md_start_m for block in sample]
        assert depths == sorted(depths)
        assert set(sample) <= set(split.blocks(LOGGED, BLOCK_M))

    def test_asking_for_more_blocks_than_exist_gives_all_of_them(self) -> None:
        split = make_test_split()
        every = split.blocks(LOGGED, BLOCK_M)
        assert split.blocks(LOGGED, BLOCK_M, count=len(every) + 100) == every

    def test_a_reversed_range_is_refused(self) -> None:
        with pytest.raises(ValueError, match="reversed or empty"):
            make_test_split().blocks((3000.0, 2000.0), BLOCK_M)

    def test_a_non_positive_height_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            make_test_split().blocks(LOGGED, 0.0)

    def test_asking_for_no_blocks_is_refused(self) -> None:
        with pytest.raises(ValueError, match="asked for"):
            make_test_split().blocks(LOGGED, BLOCK_M, count=0)


class TestCommittedFile:
    def test_it_loads_and_is_approved(self) -> None:
        splits = load_splits()
        assert not splits.is_draft, (
            "Steven approved these boundaries in GE-0045; a DRAFT marker back in the "
            "file means a training run is using splits nobody signed off"
        )
        assert splits.test_primary.well == WELL
        assert splits.test_primary.exclude_md_range_m == FINE_TUNE

    def test_the_boundaries_are_the_ones_that_were_approved(self) -> None:
        """The approval is of these numbers, so these numbers are what is frozen."""
        splits = load_splits()
        assert splits.fine_tune.include_md_range_m == FINE_TUNE
        assert splits.fine_tune.well == WELL
        assert splits.test_primary.exclude_md_range_m == FINE_TUNE
        assert splits.test_cross_well.well == "16B(78)-32"

    def test_the_fine_tune_block_is_what_the_test_split_withholds(self) -> None:
        splits = load_splits()
        assert splits.fine_tune.include_md_range_m == splits.test_primary.exclude_md_range_m
        assert splits.fine_tune.well == splits.test_primary.well

    def test_the_cross_well_split_is_the_other_well_entire(self) -> None:
        splits = load_splits()
        assert splits.test_cross_well.well == "16B(78)-32"
        assert splits.test_cross_well.exclude_md_range_m is None

    def test_splits_are_reachable_by_name(self) -> None:
        splits = load_splits()
        assert splits.named("test") is splits.test_primary
        assert splits.named("fine_tune") is splits.fine_tune
        with pytest.raises(KeyError, match="no split called"):
            splits.named("train")

    def test_the_default_path_is_the_committed_file(self) -> None:
        assert DEFAULT_SPLITS_PATH.name == "splits.yaml"
        assert DEFAULT_SPLITS_PATH.exists()


class TestTheDraftMarker:
    """``is_draft`` must keep reading the file, not report a baked-in answer."""

    def test_a_file_carrying_the_marker_still_reads_as_draft(self, tmp_path: Path) -> None:
        committed = DEFAULT_SPLITS_PATH.read_text(encoding="utf-8")
        path = tmp_path / "splits.yaml"
        path.write_text("# STATUS: DRAFT - not approved\n" + committed, encoding="utf-8")
        assert load_splits(path).is_draft

    def test_prose_mentioning_a_draft_does_not_withdraw_the_approval(self, tmp_path: Path) -> None:
        committed = DEFAULT_SPLITS_PATH.read_text(encoding="utf-8")
        path = tmp_path / "splits.yaml"
        prose = "# drafted in GE-0009, and the DRAFT history is in git\n"
        path.write_text(prose + committed, encoding="utf-8")
        assert not load_splits(path).is_draft


class TestBadFiles:
    def test_a_file_that_is_not_a_split_file_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "splits.yaml"
        path.write_text("train: {synthetic: true}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="is not a split file"):
            load_splits(path)

    def test_a_malformed_depth_range_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "splits.yaml"
        path.write_text(
            textwrap.dedent(
                """\
                fine_tune: {well: "A", md_start_m: 1.0, md_stop_m: 2.0}
                test:
                  primary: {well: "A", exclude_md_range_m: [1.0, 2.0, 3.0]}
                  cross_well: {well: "B", exclude_md_range_m: null}
                """
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="two numbers"):
            load_splits(path)
