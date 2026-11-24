"""Request and response bodies for the API (GE-0022).

Only the *envelopes* live here. Everything that describes the subsurface is a
``ge_contract`` model and is nested rather than restated: MVP.md section 5 makes
the contract the only interface between modules, and an API that defined its own
pick shape would be a second interface that drifts from the first. So
:class:`PicksResponse` carries ``list[UncertaintyRecord]`` exactly as the worker
produced them, and the JSON a client sees is the contract's JSON.
"""

from __future__ import annotations

from typing import Literal

from ge_contract import DipPickValue, UncertaintyRecord
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "ExpertsResponse",
    "HealthResponse",
    "ImageResponse",
    "InterpretBody",
    "ReviewBody",
    "ReviewResponse",
    "RunResponse",
    "PicksResponse",
]


class InterpretBody(BaseModel):
    """Ask for an interval of a known well to be interpreted.

    Uploading a DLIS file uses the multipart form on the same endpoint instead;
    this body is the "FORGE interval" half of MVP.md section 6.7.
    """

    model_config = ConfigDict(extra="forbid")

    well: str = Field(description="Well name, e.g. '16A(78)-32'.")
    md_start_m: float | None = Field(
        default=None, description="Start of the interval, metres MD. Omit for the whole log."
    )
    md_stop_m: float | None = Field(
        default=None, description="End of the interval, metres MD. Omit for the whole log."
    )

    @model_validator(mode="after")
    def _interval_runs_downward(self) -> InterpretBody:
        both_given = self.md_start_m is not None and self.md_stop_m is not None
        if both_given and self.md_stop_m <= self.md_start_m:  # type: ignore[operator]
            raise ValueError("md_stop_m must be deeper than md_start_m")
        return self


class RunResponse(BaseModel):
    """A run number and where it has got to."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: Literal["queued", "running", "done", "failed"]
    source: str = Field(description="What is being interpreted, in words.")
    n_records: int = Field(default=0, description="Picks produced so far.")
    error: str | None = Field(default=None, description="Why the run failed, if it did.")


class PicksResponse(RunResponse):
    """A finished run's picks, as contract records."""

    records: list[UncertaintyRecord] = Field(
        default_factory=list,
        description="One record per fitted plane, in the shared contract shape.",
    )


class ReviewBody(BaseModel):
    """A human's verdict on one pick."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(description="The run the pick came from.")
    md_m: float = Field(description="Depth of the pick being reviewed, metres MD.")
    decision: Literal["accept", "edit", "reject"]
    corrected: DipPickValue | None = Field(
        default=None, description="The reviewer's own orientation. Required for 'edit'."
    )
    note: str = Field(default="", description="Free text, for anything the fields cannot hold.")
    reviewer: str = Field(default="", description="Who reviewed it.")

    @model_validator(mode="after")
    def _edits_carry_a_correction(self) -> ReviewBody:
        if self.decision == "edit" and self.corrected is None:
            raise ValueError("an 'edit' must carry the corrected value")
        if self.decision != "edit" and self.corrected is not None:
            raise ValueError(f"a '{self.decision}' carries no corrected value")
        return self


class ReviewResponse(BaseModel):
    """Confirmation that a verdict was stored."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    md_m: float
    decision: Literal["accept", "edit", "reject"]
    stored_at: str = Field(description="When it was written, ISO 8601 UTC.")
    n_reviews_for_run: int = Field(description="Decisions stored against this run so far.")


class HealthResponse(BaseModel):
    """Whether the service can do its job, and not merely whether it is running.

    ``model_available`` is the one that matters. The service refuses to
    interpret without a trained checkpoint rather than quietly substituting
    something else, so a deployment with no weights is up, healthy and unable
    to answer the only question it exists for - which a liveness probe would
    never notice.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    version: str
    model_available: bool
    on_feature_threshold: float | None = Field(
        default=None,
        description=(
            "The on-feature threshold the loaded checkpoint is read at, or null when no "
            "model is loaded. A checkpoint carries the threshold it was measured at, so "
            "two deployments of the same weights at different values are two different "
            "models and this is what distinguishes them."
        ),
    )
    runs: int = Field(description="Runs this process has been asked for.")
    queued: int = Field(description="Runs not yet finished.")


class ImageResponse(BaseModel):
    """A rendered image strip and the extent it covers.

    The extent is not decoration. The viewer draws fitted sinusoids over this
    strip, and they only land in the right place if the picture says which
    depths and which azimuths its edges are - so a client never has to guess,
    and a strip can never be drawn against the wrong axis.

    The PNG is base64 so that one request carries both halves. Splitting them
    across two endpoints would let a client pair a picture with somebody else's
    extent.
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str
    well: str
    md_start_m: float = Field(description="Depth of the strip's top edge, metres MD.")
    md_stop_m: float = Field(description="Depth of its bottom edge, metres MD.")
    azimuth_start_deg: float
    azimuth_stop_deg: float
    n_rows: int = Field(description="Rows actually sent, after any downsampling.")
    n_columns: int
    hole_diameter_m: float | None = Field(
        default=None,
        description=(
            "Borehole diameter across this strip, metres. A pick's dip becomes a trace only "
            "with it, so it travels with the picture rather than being looked up separately."
        ),
    )
    png_base64: str = Field(description="The strip as a PNG; pad gaps are transparent.")


class ExpertsResponse(BaseModel):
    """Published expert picks for a well, in the shared contract shape.

    Served so the viewer can compare against them without reading the pick logs
    itself - GE-0023 requires it to take its data from the API only, and a
    stereonet "vs expert" needs the expert half.
    """

    model_config = ConfigDict(extra="forbid")

    well: str
    md_start_m: float | None = None
    md_stop_m: float | None = None
    records: list[UncertaintyRecord] = Field(
        default_factory=list, description="One record per published pick."
    )
