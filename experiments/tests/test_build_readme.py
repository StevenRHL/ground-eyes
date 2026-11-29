"""Tests for `experiments/build_readme.py`.

The important one is `test_the_committed_readme_is_not_stale`: it needs no
datasets, because both sources it renders from - `docs/results.md` and
`configs/data.yaml` - are committed files. So CI catches a README quoting a
number that a rerun has since changed, which is the failure GE-0039 found in
the program proposal (five figures, four of them drifted).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from dipnet.eval.results import read_result
from dipnet.io.registry import load_registry

build_readme = importlib.import_module("build_readme")


def test_the_committed_readme_is_not_stale() -> None:
    """The guard. Run `uv run python experiments/build_readme.py` to fix."""
    assert build_readme.main(["--check"]) == 0


def test_check_fails_on_a_stale_block(tmp_path: Path) -> None:
    """The guard has to be able to fail, or it is not a guard."""
    stale = tmp_path / "README.md"
    stale.write_text(
        f"{build_readme.CROSS_WELL_BEGIN}\nwrong\n{build_readme.CROSS_WELL_END}\n"
        f"{build_readme.RESULTS_BEGIN}\nwrong\n{build_readme.RESULTS_END}\n"
        f"{build_readme.CITATIONS_BEGIN}\nwrong\n{build_readme.CITATIONS_END}\n",
        encoding="utf-8",
    )
    assert build_readme.main(["--check", "--path", str(stale)]) == 1


def test_writing_then_checking_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "README.md"
    target.write_text(
        f"{build_readme.CROSS_WELL_BEGIN}\n{build_readme.CROSS_WELL_END}\n"
        f"{build_readme.RESULTS_BEGIN}\n{build_readme.RESULTS_END}\n"
        f"{build_readme.CITATIONS_BEGIN}\n{build_readme.CITATIONS_END}\n",
        encoding="utf-8",
    )
    assert build_readme.main(["--path", str(target)]) == 0
    assert build_readme.main(["--check", "--path", str(target)]) == 0


class TestHeadline:
    def test_it_compares_the_test_block_rows_not_the_in_sample_one(self) -> None:
        """`08-real-threshold` is an in-sample fit on 53 picks, not a test score.

        `docs/results.md` says so in terms, and it scores a different pick
        population from the baselines, so quoting it beside them would compare
        depth intervals and call the difference a model. Guarding the choice
        because the higher number is the tempting one.
        """
        names = [name for name, _label, _kind in build_readme.HEADLINE]
        assert names == [
            "05-hough-real",
            "05-edge-ransac-real",
            "05-model-real",
            "16-finetuned-16a",
        ]
        assert "08-real-threshold" not in names

    def test_every_headline_row_scores_the_same_pick_population(self) -> None:
        """A comparison across different expert picks is not a comparison."""
        counts = {read_result(name).n_expert for name, _label, _kind in build_readme.HEADLINE}
        assert len(counts) == 1, f"headline rows score different populations: {counts}"

    def test_every_headline_row_is_the_same_well_and_tolerance(self) -> None:
        rows = [read_result(name) for name, _label, _kind in build_readme.HEADLINE]
        assert len({row.well for row in rows}) == 1
        assert len({row.tolerance_m for row in rows}) == 1

    def test_the_cross_well_table_is_one_population_on_16b(self) -> None:
        rows = [read_result(name) for name, _label, _kind in build_readme.CROSS_WELL]
        assert {row.well for row in rows} == {"16B(78)-32"}
        assert len({row.n_expert for row in rows}) == 1
        assert len({row.tolerance_m for row in rows}) == 1


class TestRenderCitations:
    def test_every_registered_dataset_is_cited(self) -> None:
        """MVP.md section 11: cite every dataset, rehost none."""
        rendered = build_readme.render_citations()
        for dataset in load_registry().datasets.values():
            assert dataset.citation in rendered, dataset.key

    def test_a_dataset_without_a_doi_falls_back_to_its_landing_page(self) -> None:
        rendered = build_readme.render_citations()
        for dataset in load_registry().datasets.values():
            expected = f"https://doi.org/{dataset.doi}" if dataset.doi else dataset.landing_page
            assert f"<{expected}>" in rendered, dataset.key


class TestReplaceBlock:
    def test_missing_markers_are_an_error_not_a_silent_no_op(self) -> None:
        with pytest.raises(SystemExit, match="missing"):
            build_readme.replace_block("no markers here", "<!--a-->", "<!--b-->", "x")

    def test_markers_in_the_wrong_order_are_an_error(self) -> None:
        with pytest.raises(SystemExit, match="before"):
            build_readme.replace_block("<!--b--><!--a-->", "<!--a-->", "<!--b-->", "x")

    def test_the_markers_survive_the_replacement(self) -> None:
        out = build_readme.replace_block(
            "before<!--a-->old<!--b-->after", "<!--a-->", "<!--b-->", "new"
        )
        assert out == "before<!--a-->\nnew\n<!--b-->after"
