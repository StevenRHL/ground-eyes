"""What a human said about a pick, kept for fine-tuning later (GE-0022).

``POST /review`` exists because the MVP's value proposition is a review queue,
not an oracle: experiment 7 reports the share of picks needing human review at
a confidence threshold, and experiment 5 of MVP.md section 6.6 fine-tunes on
real labelled depth. Both need the reviews to still be there afterwards, so
these are appended to a file rather than held in memory with the jobs.

JSON Lines, one decision per line, append-only. A review is a record of what
someone said at a moment, so nothing here edits or deletes: a reviewer who
changes their mind appends another decision, and the last one for a pick wins.
That keeps the file usable as training data - a corrected pick and the
correction that produced it are both visible - and means two processes
appending at once cannot corrupt each other's lines.

Stored under ``outputs/`` which git ignores. These are real human judgements
about real wells and they are not this repository's to publish.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from ge_contract import DipPickValue

__all__ = [
    "DEFAULT_REVIEW_PATH",
    "Decision",
    "Review",
    "ReviewStore",
]

log = logging.getLogger(__name__)

DEFAULT_REVIEW_PATH: Final = Path("outputs") / "reviews" / "reviews.jsonl"
"""Relative to the repository root; ``outputs/`` is gitignored."""


class Decision(StrEnum):
    """What the reviewer did with the pick."""

    ACCEPT = "accept"
    EDIT = "edit"
    REJECT = "reject"


@dataclass(frozen=True, slots=True)
class Review:
    """One human judgement about one pick from one run."""

    run_id: str
    md_m: float
    decision: Decision
    corrected: DipPickValue | None = None
    """The reviewer's own orientation, for an ``edit``. ``None`` otherwise."""

    note: str = ""
    reviewer: str = ""
    at: dt.datetime | None = None

    def __post_init__(self) -> None:
        if self.decision is Decision.EDIT and self.corrected is None:
            raise ValueError("an edit must carry the corrected value it is editing to")
        if self.decision is not Decision.EDIT and self.corrected is not None:
            raise ValueError(
                f"a {self.decision} carries no corrected value; use 'edit' to change one"
            )
        if not self.run_id.strip():
            raise ValueError("a review must name the run it is about")

    def as_json(self) -> str:
        payload: dict[str, Any] = asdict(self)
        payload["decision"] = str(self.decision)
        payload["corrected"] = self.corrected.model_dump() if self.corrected else None
        stamped = self.at or dt.datetime.now(tz=dt.UTC)
        payload["at"] = stamped.isoformat()
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> Review:
        raw = json.loads(line)
        corrected = raw.get("corrected")
        return cls(
            run_id=str(raw["run_id"]),
            md_m=float(raw["md_m"]),
            decision=Decision(raw["decision"]),
            corrected=DipPickValue(**corrected) if corrected else None,
            note=str(raw.get("note", "")),
            reviewer=str(raw.get("reviewer", "")),
            at=dt.datetime.fromisoformat(raw["at"]) if raw.get("at") else None,
        )


class ReviewStore:
    """Append-only JSON Lines of review decisions."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, review: Review) -> Review:
        """Write one decision. Returns it with the timestamp it was stored under."""
        stamped = review if review.at is not None else _stamp(review)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(stamped.as_json() + "\n")
        log.info("review: %s on run %s at %.2f m", stamped.decision, stamped.run_id, stamped.md_m)
        return stamped

    def all(self) -> tuple[Review, ...]:
        """Every decision in the order it was made. Empty when nothing is stored yet."""
        if not self.path.exists():
            return ()
        with self._lock:
            lines = [line for line in self.path.read_text(encoding="utf-8").splitlines() if line]
        return tuple(Review.from_json(line) for line in lines)

    def for_run(self, run_id: str) -> tuple[Review, ...]:
        return tuple(review for review in self.all() if review.run_id == run_id)

    def count(self) -> int:
        return len(self.all())


def _stamp(review: Review) -> Review:
    import dataclasses  # noqa: PLC0415

    return dataclasses.replace(review, at=dt.datetime.now(tz=dt.UTC))
