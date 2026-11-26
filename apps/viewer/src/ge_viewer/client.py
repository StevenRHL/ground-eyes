"""The viewer's only way of getting anything (GE-0023).

GE-0023's fourth criterion is that the viewer reads its data from the API
alone, and this module is how that is enforced rather than merely intended:
nothing else in `ge_viewer` opens a file, imports `dipnet` or knows where a
DLIS lives. If the viewer can show it, it came through here.

That is worth the indirection because the viewer is the part a reviewer
actually uses, and a viewer that reached into the data directory would work
perfectly on Steven's laptop and nowhere else - which is exactly the bug that
only appears once it is deployed (GE-0024).

Records come back as ``ge_contract`` models, parsed here so a caller never
handles raw JSON.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any, Final

import httpx2
from ge_contract import UncertaintyRecord

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_TIMEOUT_S",
    "TRANSPORT_ERROR",
    "ApiError",
    "GroundEyesClient",
    "Strip",
    "Verdict",
]

TRANSPORT_ERROR: Final = httpx2.HTTPError
"""What an unreachable service raises, and what this module turns into `ApiError`.

Bound to a name instead of written into each ``except`` clause so that one
thing is both *used* by the code and *assertable* by a test. The clauses below
catch this, and ``TestTheHttpStackIsOneLibrary`` checks it against the library
``starlette.testclient`` builds its ``TestClient`` on - which is the pair that
has to agree (GE-0051). Spelling the library into three separate ``except``
clauses would leave nothing for a test to hold on to, and the mismatch it
guards against is invisible on every happy path.
"""

DEFAULT_BASE_URL: Final = "http://localhost:8000"
DEFAULT_TIMEOUT_S: Final = 30.0
"""Generous, because an interpretation is queued but an image is rendered on demand."""


class ApiError(RuntimeError):
    """The service answered, and the answer was no."""


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a reviewer decided about one pick.

    A dataclass rather than six arguments because this is the thing the review
    queue produces and the client sends - keeping it whole means the two cannot
    disagree about what a verdict consists of.
    """

    run_id: str
    md_m: float
    decision: str
    corrected: dict[str, Any] | None = None
    note: str = ""
    reviewer: str = ""

    def as_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "md_m": self.md_m,
            "decision": self.decision,
            "note": self.note,
            "reviewer": self.reviewer,
        }
        if self.corrected is not None:
            payload["corrected"] = self.corrected
        return payload


@dataclass(frozen=True, slots=True)
class Strip:
    """A rendered image strip and the extent needed to draw on it."""

    png: bytes
    md_start_m: float
    md_stop_m: float
    azimuth_start_deg: float
    azimuth_stop_deg: float
    hole_diameter_m: float | None

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(left, right, bottom, top)`` for ``imshow``: azimuth across, depth down."""
        return (
            self.azimuth_start_deg,
            self.azimuth_stop_deg,
            self.md_stop_m,
            self.md_start_m,
        )


class GroundEyesClient:
    """A thin client over the Ground Eyes API."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        http: httpx2.Client | None = None,
    ) -> None:
        """Talk to the service at ``base_url``.

        ``http`` replaces the client this would otherwise build. It is the seam
        the tests use: FastAPI's ``TestClient`` is itself an ``httpx2.Client``
        bound to an app, so passing one here runs the viewer against the real
        routes in process - which is the only way to catch a field renamed on
        one side of the wire.

        That seam is also why this module must stay on the **same** HTTP
        library ``starlette.testclient`` picks (GE-0051). Starlette imports
        ``httpx2`` when it can and falls back to ``httpx`` with a deprecation
        warning, so an environment holding both hands this class a client
        whose ``HTTPError`` is a *different* class from the one caught below -
        and an unreachable service then raises past ``ApiError`` instead of
        becoming one. Every happy-path test still passes; only a viewer facing
        a dead API notices. ``TestTheHttpStackIsOneLibrary`` pins it.
        """
        self._http = (
            http
            if http is not None
            else httpx2.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> GroundEyesClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        given = {key: value for key, value in params.items() if value is not None}
        try:
            response = self._http.get(path, params=given)
        except TRANSPORT_ERROR as error:
            raise ApiError(
                f"could not reach the service at {self._http.base_url}: {error}"
            ) from error
        return _body(response, path)

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def model_available(self) -> bool:
        """Whether the service can interpret anything at all.

        Worth asking before offering a run: the service starts happily without
        a checkpoint and refuses individual runs with a reason (GE-0022), which
        is friendlier to show up front than as a failed job.
        """
        return bool(self.health().get("model_available", False))

    def interpret(
        self, well: str, *, md_start_m: float | None = None, md_stop_m: float | None = None
    ) -> str:
        """Queue a run and return its run number."""
        payload = {"well": well, "md_start_m": md_start_m, "md_stop_m": md_stop_m}
        try:
            response = self._http.post(
                "/interpret", json={k: v for k, v in payload.items() if v is not None}
            )
        except TRANSPORT_ERROR as error:
            raise ApiError(f"could not reach the service: {error}") from error
        return str(_body(response, "/interpret")["run_id"])

    def picks(self, run_id: str) -> tuple[str, list[UncertaintyRecord]]:
        """A run's status and whatever picks it has produced."""
        body = self._get(f"/picks/{run_id}")
        return str(body["status"]), _records(body)

    def experts(
        self, well: str, *, md_start_m: float | None = None, md_stop_m: float | None = None
    ) -> list[UncertaintyRecord]:
        return _records(self._get(f"/experts/{well}", md_start_m=md_start_m, md_stop_m=md_stop_m))

    def strip(self, run_id: str) -> Strip:
        body = self._get(f"/image/{run_id}")
        return Strip(
            png=base64.b64decode(body["png_base64"]),
            md_start_m=float(body["md_start_m"]),
            md_stop_m=float(body["md_stop_m"]),
            azimuth_start_deg=float(body["azimuth_start_deg"]),
            azimuth_stop_deg=float(body["azimuth_stop_deg"]),
            hole_diameter_m=(
                None if body.get("hole_diameter_m") is None else float(body["hole_diameter_m"])
            ),
        )

    def review(self, verdict: Verdict) -> dict[str, Any]:
        """Send a verdict on one pick."""
        payload = verdict.as_payload()
        try:
            response = self._http.post("/review", json=payload)
        except TRANSPORT_ERROR as error:
            raise ApiError(f"could not reach the service: {error}") from error
        return _body(response, "/review")


def _body(response: httpx2.Response, path: str) -> dict[str, Any]:
    if response.is_success:
        parsed: dict[str, Any] = response.json()
        return parsed
    detail = ""
    try:
        detail = str(response.json().get("detail", ""))
    except ValueError:  # pragma: no cover - a non-JSON error body
        detail = response.text
    raise ApiError(f"{path} answered {response.status_code}: {detail}")


def _records(body: dict[str, Any]) -> list[UncertaintyRecord]:
    return [UncertaintyRecord(**raw) for raw in body.get("records", [])]
