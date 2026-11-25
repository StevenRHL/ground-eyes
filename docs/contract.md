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

## `UncertaintyRecord`

One claim about the subsurface, with its uncertainty.

| Field | Type | Description |
|---|---|---|
| `source` | `str` | Module that produced the record, e.g. 'dipnet'. |
| `version` | `str` | Version of the producing module, e.g. '0.1.0'. |
| `where` | `Where` | Well and depth the record refers to. |
| `quantity` | `str` | What is being claimed, e.g. 'dip_pick'. |
| `value` | `DipPickValue | float | None` | The claim itself: a typed payload for 'dip_pick', or the P50 for continuous quantities. |
| `confidence` | `float` | Calibrated probability that the claim is correct, in [0, 1]. |
| `p10` | `float | None` (optional) | 10th percentile for continuous quantities, else null. |
| `p50` | `float | None` (optional) | 50th percentile for continuous quantities, else null. |
| `p90` | `float | None` (optional) | 90th percentile for continuous quantities, else null. |
| `samples_uri` | `str | None` (optional) | Optional URI to posterior samples backing the quantiles, else null. |

## `Where`

Location of a record: well name and measured depth.

| Field | Type | Description |
|---|---|---|
| `well` | `str` | Well name, e.g. '16A(78)-32'. |
| `md_m` | `float` | Measured depth in metres along the borehole. |

## `DipPickValue`

The value payload for ``quantity == 'dip_pick'``: one planar feature.

| Field | Type | Description |
|---|---|---|
| `dip_deg` | `float` | Dip angle from horizontal, degrees (0 = flat). |
| `azimuth_deg` | `float` | Dip azimuth, degrees clockwise from north (direction of steepest descent). |
| `type` | `Literal['bed_boundary', 'conductive_fracture', 'resistive_fracture', 'induced_fracture']` | Feature class of the picked plane. |

## JSON Schema

```json
{
  "$defs": {
    "DipPickValue": {
      "additionalProperties": false,
      "description": "The value payload for ``quantity == 'dip_pick'``: one planar feature.",
      "properties": {
        "dip_deg": {
          "description": "Dip angle from horizontal, degrees (0 = flat).",
          "maximum": 90.0,
          "minimum": 0.0,
          "title": "Dip Deg",
          "type": "number"
        },
        "azimuth_deg": {
          "description": "Dip azimuth, degrees clockwise from north (direction of steepest descent).",
          "maximum": 360.0,
          "minimum": 0.0,
          "title": "Azimuth Deg",
          "type": "number"
        },
        "type": {
          "description": "Feature class of the picked plane.",
          "enum": [
            "bed_boundary",
            "conductive_fracture",
            "resistive_fracture",
            "induced_fracture"
          ],
          "title": "Type",
          "type": "string"
        }
      },
      "required": [
        "dip_deg",
        "azimuth_deg",
        "type"
      ],
      "title": "DipPickValue",
      "type": "object"
    },
    "Where": {
      "additionalProperties": false,
      "description": "Location of a record: well name and measured depth.",
      "properties": {
        "well": {
          "description": "Well name, e.g. '16A(78)-32'.",
          "title": "Well",
          "type": "string"
        },
        "md_m": {
          "description": "Measured depth in metres along the borehole.",
          "title": "Md M",
          "type": "number"
        }
      },
      "required": [
        "well",
        "md_m"
      ],
      "title": "Where",
      "type": "object"
    }
  },
  "additionalProperties": false,
  "description": "One claim about the subsurface, with its uncertainty.\n\nDiscrete quantities (``dip_pick``) carry a typed ``value`` and a\n``confidence``. Continuous quantities (e.g. ``fracture_intensity_per_m``)\nfill ``p10``/``p50``/``p90`` and set ``value`` to the P50.",
  "properties": {
    "source": {
      "description": "Module that produced the record, e.g. 'dipnet'.",
      "title": "Source",
      "type": "string"
    },
    "version": {
      "description": "Version of the producing module, e.g. '0.1.0'.",
      "title": "Version",
      "type": "string"
    },
    "where": {
      "$ref": "#/$defs/Where",
      "description": "Well and depth the record refers to."
    },
    "quantity": {
      "description": "What is being claimed, e.g. 'dip_pick'.",
      "title": "Quantity",
      "type": "string"
    },
    "value": {
      "anyOf": [
        {
          "$ref": "#/$defs/DipPickValue"
        },
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "description": "The claim itself: a typed payload for 'dip_pick', or the P50 for continuous quantities.",
      "title": "Value"
    },
    "confidence": {
      "description": "Calibrated probability that the claim is correct, in [0, 1].",
      "maximum": 1.0,
      "minimum": 0.0,
      "title": "Confidence",
      "type": "number"
    },
    "p10": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "description": "10th percentile for continuous quantities, else null.",
      "title": "P10"
    },
    "p50": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "description": "50th percentile for continuous quantities, else null.",
      "title": "P50"
    },
    "p90": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "description": "90th percentile for continuous quantities, else null.",
      "title": "P90"
    },
    "samples_uri": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "description": "Optional URI to posterior samples backing the quantiles, else null.",
      "title": "Samples Uri"
    }
  },
  "required": [
    "source",
    "version",
    "where",
    "quantity",
    "value",
    "confidence"
  ],
  "title": "UncertaintyRecord",
  "type": "object"
}
```
