"""The public demo page keeps the two promises it makes about itself (GE-0054).

`apps/web/` is static - no Python, no build step - so there is nothing there for
pytest to import. What these tests check is that the hand-written page has not
drifted from the Python it depends on, which is the one failure a static site
cannot catch for itself.

It lives under `apps/viewer/tests/` because that is a collected test path
(`pyproject.toml`) and because `apps/` is one owner's area (MVP.md section 7).
Giving `apps/web/` its own test directory would mean editing the root
`pyproject.toml`, which belongs to a different owner and a different ticket.

Two promises:

1. **The review download is the service's own format.** The page builds JSON
   Lines in JavaScript, so nothing but a test like this notices when
   `ge_worker.reviews.Review` gains or renames a field and the downloaded file
   silently stops being loadable.
2. **No measured number is typed into the markup.** MVP.md section 11 allows
   only figures a script produced and `docs/results.md` records, and GE-0039
   had to remove five hard-coded figures from the proposal that "had each been
   true once". A web page is the easiest place in this repository for that to
   happen again.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from ge_worker.reviews import Decision, Review

WEB = Path(__file__).resolve().parents[2] / "web"
APP_JS = WEB / "app.js"
INDEX = WEB / "index.html"


def test_the_page_is_where_this_expects_it() -> None:
    assert APP_JS.is_file()
    assert INDEX.is_file()


class TestTheReviewDownloadMatchesTheService:
    """`ge_worker.reviews.Review.as_json` is the shape a reviewer's file must have."""

    def service_keys(self) -> list[str]:
        payload = Review(run_id="x", md_m=1.0, decision=Decision.ACCEPT).as_json()
        return sorted(json.loads(payload))

    def page_keys(self) -> list[str]:
        """The keys `asJsonl` writes, read out of the JavaScript object literal."""
        source = APP_JS.read_text(encoding="utf-8")
        block = re.search(r"const at = new Date\(\).toISOString\(\);(.+?)\.join\(", source, re.S)
        assert block is not None, "asJsonl no longer looks the way this test reads it"
        return sorted(set(re.findall(r"^\s{10}(\w+):", block.group(1), re.M)))

    def test_the_page_writes_exactly_the_fields_the_service_reads(self) -> None:
        assert self.page_keys() == self.service_keys()

    def test_a_line_the_page_would_write_parses_as_a_review(self) -> None:
        """The end-to-end check: the service's own parser accepts the page's output.

        Keys matching is necessary and not sufficient - `decision` has to be one
        of the service's words and `at` has to be a timestamp it can read.
        """
        line = json.dumps(
            {
                "at": "2026-11-26T11:58:32.703Z",
                "corrected": None,
                "decision": "accept",
                "md_m": 1682.3225338138898,
                "note": "reviewed in the Ground Eyes public demo",
                "reviewer": "",
                "run_id": "16a-01",
            },
            sort_keys=True,
        )
        review = Review.from_json(line)
        assert review.run_id == "16a-01"
        assert str(review.decision) == "accept"
        assert review.corrected is None

    @pytest.mark.parametrize("decision", ["accept", "edit", "reject"])
    def test_every_decision_the_page_offers_is_one_the_service_knows(self, decision: str) -> None:
        source = APP_JS.read_text(encoding="utf-8")
        assert f'"{decision}"' in source
        # The word the page writes has to be one the service's enum accepts, or
        # `Review.from_json` rejects the downloaded line.
        assert Decision(decision) in set(Decision)


class TestNoMeasuredNumberIsTypedIntoTheMarkup:
    """Every figure comes from `data/results.json`, which is read from results.md."""

    def test_the_html_holds_no_three_decimal_figure(self) -> None:
        """Three decimals is the shape every metric in this project takes.

        Precision, recall, F1, ECE and the orientation shares are all written
        to three places by `dipnet.eval.report`. Catching that pattern catches
        a pasted metric without flagging ordinary prose like a licence version
        or a depth tolerance.
        """
        found = re.findall(r"\d+\.\d{3,}", INDEX.read_text(encoding="utf-8"))
        assert found == [], f"metric-shaped numbers in index.html: {found}"

    def test_the_results_table_is_empty_in_the_markup(self) -> None:
        """The rows arrive from JSON; a row in the HTML would be a frozen copy."""
        html = INDEX.read_text(encoding="utf-8")
        table = re.search(r'<table id="results-table">(.+?)</table>', html, re.S)
        assert table is not None
        assert "<tbody></tbody>" in re.sub(r"\s+", "", table.group(1)).replace("\n", "")

    def test_the_page_does_not_claim_to_beat_commercial_software(self) -> None:
        """MVP.md section 11, and the one claim this project may never make."""
        text = INDEX.read_text(encoding="utf-8").lower()
        assert "open benchmark" in text
        for forbidden in ("beats commercial", "better than commercial", "state of the art"):
            assert forbidden not in text

    def test_the_page_keeps_the_granite_caveat(self) -> None:
        """MVP.md section 3 asks for it in all write-ups, and this is one."""
        text = INDEX.read_text(encoding="utf-8").lower()
        assert "granite" in text
        assert "recorded runs" in text, "the page must say it is not live inference"


class TestTheInSampleRowsAreMarked:
    """The table's highest F1 is an in-sample fit, and must not read as a win.

    README.md refuses to quote `08-real-threshold` beside the baselines
    because it chose its threshold on the blocks it then scored, over a
    different depth interval and a different pick count. The page prints all
    six rows in one table, so without a mark it makes exactly the comparison
    the README declines to.
    """

    IN_SAMPLE = ("08-real-threshold", "13-fitter-gates")

    @pytest.mark.parametrize("run", IN_SAMPLE)
    def test_the_script_knows_which_rows_chose_their_own_operating_point(self, run: str) -> None:
        source = APP_JS.read_text(encoding="utf-8")
        marker = re.search(r"const IN_SAMPLE = new Set\(\[(.*?)\]\)", source, re.S)
        assert marker is not None, "app.js no longer marks the in-sample rows"
        assert f'"{run}"' in marker.group(1)

    def test_every_marked_run_is_one_the_export_actually_publishes(self) -> None:
        """A mark on a row that is not there would be silent, so check the data."""
        published = json.loads((WEB / "data" / "results.json").read_text(encoding="utf-8"))
        assert set(self.IN_SAMPLE) <= set(published)

    def test_the_marked_rows_scored_a_different_pick_count_from_the_test_rows(self) -> None:
        """What the mark is about, read from the export rather than asserted as a number."""
        published = json.loads((WEB / "data" / "results.json").read_text(encoding="utf-8"))
        test_rows = {
            row["n_expert"]
            for name, row in published.items()
            if name not in self.IN_SAMPLE and row["well"] != "synthetic"
        }
        marked = {published[name]["n_expert"] for name in self.IN_SAMPLE}
        assert marked.isdisjoint(test_rows), (
            "the marked rows now score the same picks as the test rows - "
            "if that is real, the mark is wrong"
        )

    def test_the_page_explains_the_tag(self) -> None:
        html = INDEX.read_text(encoding="utf-8")
        assert "in-sample" in html
        assert "matched / expert" in html, "the footnote points at the column that shows it"


class TestThePageDrawsNoGeometry:
    """ADR 0004: the sinusoid equation stays in Python, where a test checks it."""

    def test_no_trigonometry_in_the_page_script(self) -> None:
        """`trace_depths` is safe only because `TestTraceAgreesWithDipnet` exists.

        A JavaScript reimplementation would have no such guard, so the page
        lays out pre-rendered figures and does no maths. `Math.tan` or
        `Math.cos` appearing here means someone started drawing sinusoids.
        """
        source = APP_JS.read_text(encoding="utf-8")
        for banned in ("Math.tan", "Math.cos", "Math.sin", "Math.atan"):
            assert banned not in source, f"{banned} suggests geometry moved into the page"
