"""Tests for the shared uncertainty contract (written before the implementation).

Covers the example record in MVP.md section 5, the continuous p10/p50/p90
case, validation rules and JSON round-tripping.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from ge_contract import DipPickValue, UncertaintyRecord, Where
from ge_contract.docs import contract_markdown
from pydantic import ValidationError

# The example record from MVP.md section 5, verbatim.
MVP_EXAMPLE = {
    "source": "dipnet",
    "version": "0.1.0",
    "where": {"well": "16A(78)-32", "md_m": 2410.5},
    "quantity": "dip_pick",
    "value": {"dip_deg": 62.0, "azimuth_deg": 118.0, "type": "conductive_fracture"},
    "confidence": 0.81,
    "p10": None,
    "p50": None,
    "p90": None,
    "samples_uri": None,
}


def make_continuous(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "source": "dipnet",
        "version": "0.1.0",
        "where": {"well": "16A(78)-32", "md_m": 2410.5},
        "quantity": "fracture_intensity_per_m",
        "value": 3.2,
        "confidence": 0.7,
        "p10": 1.1,
        "p50": 3.2,
        "p90": 6.0,
        "samples_uri": None,
    }
    record.update(overrides)
    return record


class TestMvpExample:
    def test_example_record_validates(self) -> None:
        record = UncertaintyRecord.model_validate(MVP_EXAMPLE)
        assert record.source == "dipnet"
        assert record.where == Where(well="16A(78)-32", md_m=2410.5)
        assert isinstance(record.value, DipPickValue)
        assert record.value.dip_deg == MVP_EXAMPLE["value"]["dip_deg"]  # type: ignore[index]
        assert record.value.type == "conductive_fracture"

    def test_json_round_trip(self) -> None:
        record = UncertaintyRecord.model_validate(MVP_EXAMPLE)
        again = UncertaintyRecord.model_validate_json(record.model_dump_json())
        assert again == record

    def test_round_trip_matches_original_dict(self) -> None:
        record = UncertaintyRecord.model_validate(MVP_EXAMPLE)
        assert record.model_dump(mode="json") == MVP_EXAMPLE


class TestContinuous:
    def test_continuous_record_validates(self) -> None:
        record = UncertaintyRecord.model_validate(make_continuous())
        assert record.value == record.p50 == make_continuous()["p50"]

    def test_quantile_order_enforced(self) -> None:
        with pytest.raises(ValidationError, match="p10 <= p50 <= p90"):
            UncertaintyRecord.model_validate(make_continuous(p10=5.0, p50=3.2, value=3.2))

    def test_value_must_equal_p50(self) -> None:
        with pytest.raises(ValidationError, match="value.*p50"):
            UncertaintyRecord.model_validate(make_continuous(value=2.0))

    def test_partial_quantiles_rejected(self) -> None:
        with pytest.raises(ValidationError, match="all of p10, p50, p90 or none"):
            UncertaintyRecord.model_validate(make_continuous(p90=None))

    def test_json_round_trip(self) -> None:
        record = UncertaintyRecord.model_validate(make_continuous())
        assert UncertaintyRecord.model_validate_json(record.model_dump_json()) == record


class TestValidation:
    @pytest.mark.parametrize("confidence", [-0.1, 1.1])
    def test_confidence_bounds(self, confidence: float) -> None:
        with pytest.raises(ValidationError):
            UncertaintyRecord.model_validate({**MVP_EXAMPLE, "confidence": confidence})

    @pytest.mark.parametrize("dip_deg", [-1.0, 90.5])
    def test_dip_bounds(self, dip_deg: float) -> None:
        with pytest.raises(ValidationError):
            DipPickValue(dip_deg=dip_deg, azimuth_deg=0.0, type="bed_boundary")

    @pytest.mark.parametrize("azimuth_deg", [-1.0, 360.5])
    def test_azimuth_bounds(self, azimuth_deg: float) -> None:
        with pytest.raises(ValidationError):
            DipPickValue(dip_deg=10.0, azimuth_deg=azimuth_deg, type="bed_boundary")

    def test_feature_type_restricted(self) -> None:
        with pytest.raises(ValidationError):
            DipPickValue.model_validate(
                {"dip_deg": 10.0, "azimuth_deg": 0.0, "type": "open_fracture"}
            )

    def test_dip_pick_requires_dip_value(self) -> None:
        with pytest.raises(ValidationError, match="dip_pick"):
            UncertaintyRecord.model_validate({**MVP_EXAMPLE, "value": 1.0})

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            UncertaintyRecord.model_validate({**MVP_EXAMPLE, "extra": 1})

    def test_all_four_feature_types_accepted(self) -> None:
        for feature in (
            "bed_boundary",
            "conductive_fracture",
            "resistive_fracture",
            "induced_fracture",
        ):
            pick = DipPickValue(dip_deg=5.0, azimuth_deg=10.0, type=feature)
            assert pick.type == feature


class TestDocs:
    def test_contract_doc_is_in_sync(self) -> None:
        """docs/contract.md must match the generated schema doc exactly."""
        doc = Path(__file__).resolve().parents[3] / "docs" / "contract.md"
        assert doc.read_text(encoding="utf-8") == contract_markdown(), (
            "docs/contract.md is stale; run: uv run python -m ge_contract.docs"
        )
