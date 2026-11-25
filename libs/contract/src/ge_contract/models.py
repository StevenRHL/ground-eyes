"""The shared uncertainty contract: the only interface between Ground Eyes modules.

Every module emits ``UncertaintyRecord`` objects of the shape defined in
MVP.md section 5. Changing this schema requires an ADR, which is the whole gate
(MVP.md section 11).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FeatureType = Literal[
    "bed_boundary",
    "conductive_fracture",
    "resistive_fracture",
    "induced_fracture",
]
"""The four feature classes every module maps its labels to."""


class Where(BaseModel):
    """Location of a record: well name and measured depth."""

    model_config = ConfigDict(extra="forbid")

    well: str = Field(description="Well name, e.g. '16A(78)-32'.")
    md_m: float = Field(description="Measured depth in metres along the borehole.")


class DipPickValue(BaseModel):
    """The value payload for ``quantity == 'dip_pick'``: one planar feature."""

    model_config = ConfigDict(extra="forbid")

    dip_deg: float = Field(
        ge=0.0, le=90.0, description="Dip angle from horizontal, degrees (0 = flat)."
    )
    azimuth_deg: float = Field(
        ge=0.0,
        le=360.0,
        description="Dip azimuth, degrees clockwise from north (direction of steepest descent).",
    )
    type: FeatureType = Field(description="Feature class of the picked plane.")


class UncertaintyRecord(BaseModel):
    """One claim about the subsurface, with its uncertainty.

    Discrete quantities (``dip_pick``) carry a typed ``value`` and a
    ``confidence``. Continuous quantities (e.g. ``fracture_intensity_per_m``)
    fill ``p10``/``p50``/``p90`` and set ``value`` to the P50.
    """

    model_config = ConfigDict(extra="forbid")

    source: str = Field(description="Module that produced the record, e.g. 'dipnet'.")
    version: str = Field(description="Version of the producing module, e.g. '0.1.0'.")
    where: Where = Field(description="Well and depth the record refers to.")
    quantity: str = Field(description="What is being claimed, e.g. 'dip_pick'.")
    value: DipPickValue | float | None = Field(
        description="The claim itself: a typed payload for 'dip_pick', or the P50 "
        "for continuous quantities."
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Calibrated probability that the claim is correct, in [0, 1]."
    )
    p10: float | None = Field(
        default=None, description="10th percentile for continuous quantities, else null."
    )
    p50: float | None = Field(
        default=None, description="50th percentile for continuous quantities, else null."
    )
    p90: float | None = Field(
        default=None, description="90th percentile for continuous quantities, else null."
    )
    samples_uri: str | None = Field(
        default=None,
        description="Optional URI to posterior samples backing the quantiles, else null.",
    )

    @model_validator(mode="after")
    def check_consistency(self) -> UncertaintyRecord:
        quantiles = (self.p10, self.p50, self.p90)
        n_quantiles = len(quantiles)
        n_set = sum(q is not None for q in quantiles)
        if n_set not in (0, n_quantiles):
            raise ValueError("set all of p10, p50, p90 or none of them")
        if n_set == n_quantiles:
            p10, p50, p90 = quantiles
            assert p10 is not None and p50 is not None and p90 is not None
            if not p10 <= p50 <= p90:
                raise ValueError(f"require p10 <= p50 <= p90, got {p10}, {p50}, {p90}")
            if self.value != p50:
                raise ValueError(f"continuous value ({self.value}) must equal p50 ({p50})")
        if self.quantity == "dip_pick" and not isinstance(self.value, DipPickValue):
            raise ValueError("quantity 'dip_pick' requires a DipPickValue payload in value")
        return self
