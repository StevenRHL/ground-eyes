"""Generate docs/contract.md from the models, so the doc can never drift.

Run with: uv run python -m ge_contract.docs
A test asserts the committed file matches this module's output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ge_contract.models import DipPickValue, UncertaintyRecord, Where

HEADER = """\
# The uncertainty contract

<!-- GENERATED FILE: do not edit by hand. Regenerate with:
     uv run python -m ge_contract.docs -->

Every Ground Eyes module communicates with the others **only** through records
of this shape, defined in `libs/contract` (`ge_contract`). The schema comes
from MVP.md section 5; changing it requires an ADR, which is the whole gate.

Discrete quantities (`dip_pick`) carry a typed `value` and a `confidence`.
Continuous quantities (for example `fracture_intensity_per_m`) fill
`p10`/`p50`/`p90` and set `value` to the P50.

## Example record

```json
{
  "source": "dipnet",
  "version": "0.1.0",
  "where": {"well": "16A(78)-32", "md_m": 2410.5},
  "quantity": "dip_pick",
  "value": {"dip_deg": 62.0, "azimuth_deg": 118.0, "type": "conductive_fracture"},
  "confidence": 0.81,
  "p10": null, "p50": null, "p90": null,
  "samples_uri": null
}
```
"""


def field_rows(model: type[BaseModel]) -> str:
    rows = ["| Field | Type | Description |", "|---|---|---|"]
    schema = model.model_json_schema()
    required = set(schema.get("required", []))
    for name, info in model.model_fields.items():
        annotation = str(info.annotation).replace("typing.", "")
        annotation = annotation.removeprefix("<class '").removesuffix("'>")
        annotation = annotation.replace("ge_contract.models.", "")
        optional = "" if name in required else " (optional)"
        rows.append(f"| `{name}` | `{annotation}`{optional} | {info.description or ''} |")
    return "\n".join(rows)


def contract_markdown() -> str:
    parts = [HEADER]
    for model in (UncertaintyRecord, Where, DipPickValue):
        parts.append(f"## `{model.__name__}`\n")
        doc = (model.__doc__ or "").strip().splitlines()[0]
        parts.append(doc + "\n")
        parts.append(field_rows(model) + "\n")
    parts.append("## JSON Schema\n")
    schema: dict[str, Any] = UncertaintyRecord.model_json_schema()
    parts.append("```json\n" + json.dumps(schema, indent=2) + "\n```")
    return "\n".join(parts) + "\n"


def main() -> int:
    target = Path(__file__).resolve().parents[4] / "docs" / "contract.md"
    target.write_text(contract_markdown(), encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
