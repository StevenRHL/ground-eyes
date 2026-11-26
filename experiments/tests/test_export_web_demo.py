"""The committed web bundle is consistent with the repository it ships from (GE-0053).

**Why these tests check the artefact and not the script.** The exporter needs a
checkpoint and the 13 GB FORGE download, and ADR 0002 keeps both out of git -
so CI cannot run it, and a test that tried would either skip in CI or drag real
data into it. What CI *can* do is check that what was committed still agrees
with the repository: the numbers against `docs/results.md`, the records against
the contract, the windows against `configs/splits.yaml`, and the whole bundle
against ADR 0004's size budget.

That is the failure worth catching. The bundle is generated on one laptop and
read by the public, so the ways it goes wrong are staleness and hand-editing -
a figure typed into `results.json` to make the page read better, or a bundle
left behind after a retrain. Both fail here.

The pure helpers are unit-tested directly, since those need nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from dipnet.eval.results import read_result
from dipnet.eval.splits import load_splits
from export_web_demo import (
    RESULT_ROWS,
    SIZE_BUDGET_BYTES,
    WINDOW_HEIGHT_M,
    _spread,
    measured_results,
)
from ge_contract import UncertaintyRecord

BUNDLE = Path(__file__).resolve().parents[2] / "apps" / "web" / "data"


def read(name: str) -> Any:
    return json.loads((BUNDLE / name).read_text(encoding="utf-8"))


def test_the_bundle_is_committed() -> None:
    """A missing bundle is a failure, not a skip.

    The bundle is tracked (ADR 0004: it cannot be built in CI, because no
    runner has weights), so every clone has it and its absence means something
    removed it. Guarding the rest of this file with `skipif` would have turned
    that into a quiet pass - the one outcome worse than a red build, since the
    deployed page reads these files.
    """
    assert (BUNDLE / "runs.json").is_file(), "run experiments/export_web_demo.py"
    assert (BUNDLE / "results.json").is_file()


@pytest.fixture
def manifest() -> Any:
    return read("runs.json")


class TestTheNumbersComeFromResultsMd:
    """MVP.md section 11: no figure the page shows may be one no script produced."""

    def test_every_metric_matches_the_row_it_claims_to_quote(self) -> None:
        """The committed `results.json` against `docs/results.md`, cell by cell.

        This is the test that makes the page trustworthy. If a number is ever
        edited into the JSON by hand, or a rerun moves a row and the bundle is
        not regenerated, the two stop agreeing and this fails.
        """
        assert read("results.json") == measured_results()

    def test_each_quoted_row_exists_and_carries_its_own_name(self) -> None:
        for name in RESULT_ROWS:
            assert read_result(name).name == name

    def test_the_bundle_quotes_every_row_the_exporter_promises(self) -> None:
        assert set(read("results.json")) == set(RESULT_ROWS)


class TestTheRecordsAreContractRecords:
    """MVP.md section 6.7: all API outputs use the contract schema.

    The static files stand in for the API here, so they owe the same shape -
    and they get it for free only as long as nothing hand-writes a record.
    """

    def test_every_predicted_and_expert_record_validates(self, manifest: Any) -> None:
        seen = 0
        for run in manifest["runs"]:
            picks = read(run["files"]["picks"])
            for raw in (*picks["records"], *picks["experts"]):
                record = UncertaintyRecord(**raw)
                assert record.quantity == "dip_pick"
                assert 0.0 <= record.confidence <= 1.0
                seen += 1
        assert seen > 0, "a bundle with no records at all is not a demo"

    def test_the_counts_in_the_manifest_match_the_files(self, manifest: Any) -> None:
        """A manifest that disagrees with its own files is how a page lies quietly."""
        for run in manifest["runs"]:
            picks = read(run["files"]["picks"])
            assert run["predicted_count"] == len(picks["records"])
            assert run["expert_count"] == len(picks["experts"])

    def test_the_queue_is_the_predicted_depths_in_confidence_order(self, manifest: Any) -> None:
        """The review order is precomputed, so the page cannot re-derive it wrongly."""
        for run in manifest["runs"]:
            records = [UncertaintyRecord(**raw) for raw in read(run["files"]["picks"])["records"]]
            by_depth = {round(record.where.md_m, 3): record for record in records}
            queue = run["queue_md_m"]
            assert len(queue) == len(records)
            confidences = [by_depth[depth].confidence for depth in queue]
            assert confidences == sorted(confidences)


class TestNoWindowShowsADepthItShouldNot:
    """`configs/splits.yaml` decides which depths may be shown, not the exporter."""

    def test_every_real_window_lies_inside_the_primary_test_split(self, manifest: Any) -> None:
        split = load_splits().test_primary
        real = [run for run in manifest["runs"] if run["domain"] == "real"]
        assert real, "the bundle should show real rock, not only generated strips"
        for run in real:
            assert run["well"] == split.well
            assert split.holds(run["md_start_m"])
            assert split.holds(run["md_stop_m"])

    def test_no_real_window_reaches_into_the_fine_tune_block(self, manifest: Any) -> None:
        """The reserved interval is where thresholds were fitted (GE-0033).

        Showing it beside test results would put a figure fitted on those
        depths next to a window drawn from them.
        """
        fine_tune = load_splits().fine_tune
        for run in manifest["runs"]:
            if run["domain"] != "real":
                continue
            assert not fine_tune.holds(run["md_start_m"])
            assert not fine_tune.holds(run["md_stop_m"])

    def test_each_real_window_is_the_configured_height(self, manifest: Any) -> None:
        for run in manifest["runs"]:
            if run["domain"] == "real":
                height = run["md_stop_m"] - run["md_start_m"]
                assert height == pytest.approx(WINDOW_HEIGHT_M, abs=0.05)


class TestTheBundleStaysSmall:
    """ADR 0004 admits this bundle into git on the condition that it stays small."""

    def test_the_whole_bundle_is_inside_the_budget(self) -> None:
        total = sum(path.stat().st_size for path in BUNDLE.rglob("*") if path.is_file())
        assert total <= SIZE_BUDGET_BYTES, (
            f"{total / 1024 / 1024:.1f} MB exceeds ADR 0004's "
            f"{SIZE_BUDGET_BYTES / 1024 / 1024:.0f} MB budget"
        )

    def test_every_file_the_manifest_names_exists(self, manifest: Any) -> None:
        for run in manifest["runs"]:
            for role, relative in run["files"].items():
                assert (BUNDLE / relative).is_file(), f"{run['id']} is missing its {role}"

    def test_the_strip_is_a_png_and_the_rest_are_svg(self, manifest: Any) -> None:
        """PNG for the raster strip, SVG for the vector plots - the size split."""
        for run in manifest["runs"]:
            strip = (BUNDLE / run["files"]["strip"]).read_bytes()
            assert strip[:8] == b"\x89PNG\r\n\x1a\n"
            for role in ("tadpole", "stereonet", "rose"):
                text = (BUNDLE / run["files"][role]).read_text(encoding="utf-8")
                assert "<svg" in text


class TestTheBundleSaysWhatMadeIt:
    """A stale bundle has to be visible, because nothing else would notice."""

    def test_the_checkpoint_and_a_threshold_are_recorded(self, manifest: Any) -> None:
        assert manifest["checkpoint"].endswith(".pt")
        for run in manifest["runs"]:
            assert 0.0 < run["threshold"] <= 1.0

    def test_the_synthetic_window_is_there_to_show_the_gap(self, manifest: Any) -> None:
        """The sim-to-real contrast is the project's actual finding (GE-0035)."""
        domains = {run["domain"] for run in manifest["runs"]}
        assert {"real", "synthetic"} <= domains


class TestSpread:
    """The window picker, which has no dependencies and so is tested directly."""

    def test_it_takes_everything_when_asked_for_more_than_exists(self) -> None:
        assert _spread(3, 5) == [0, 1, 2]

    def test_it_includes_both_ends(self) -> None:
        total = 100
        picked = _spread(total, 5)
        assert picked[0] == 0
        assert picked[-1] == total - 1

    def test_it_spreads_rather_than_clustering(self) -> None:
        assert _spread(9, 5) == [0, 2, 4, 6, 8]

    def test_one_window_is_the_first(self) -> None:
        assert _spread(10, 1) == [0]

    def test_it_never_repeats_an_index(self) -> None:
        picked = _spread(7, 6)
        assert len(picked) == len(set(picked))
