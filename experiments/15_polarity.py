"""Experiment 15: does the network read real images the right way up? (GE-0073)

The generator draws resistivity, so a conductive fracture is a *low* value in
everything the network was trained on. Every processed FORGE image is
conductivity - 16A is labelled ``1/OHMM``, and GE-0010 and GE-0072 found the
picks land only with high values read as conductive - and `normalise` (a log,
then a per-strip standardisation) removes scale and offset but not sign. Until
GE-0073 `read_fmi` returned the published values, so the network saw every
real contrast inverted.

The type head is the direct test, because sign is the only thing the
generator gives it to tell `conductive_fracture` from `resistive_fracture`
(`10-type-identifiability`). So on the two wells whose image axis is
established (`experiments/14_well_alignment.py`), each expert pick's own
sinusoid is drawn onto the network's prediction, and the type head's call is
read at the pixels it passes through - once with the image as published, once
as `read_fmi` now returns it. Detection is measured too, but it is the weaker
test: a dense mask can find traces either way up.

    uv run python experiments/15_polarity.py
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from dipnet.eval.alignment import apparent_plane
from dipnet.eval.azimuth import ColumnFrame, Handedness, ImageAxis, radial_angles_deg
from dipnet.eval.results import record_note
from dipnet.geometry import sinusoid_depth_m
from dipnet.io import wells
from dipnet.io.dlis import DYNAMIC_FULL_SCALE, FmiImage
from dipnet.io.picks import WELL_16B, WELL_5832, Pick, load_picks
from dipnet.io.registry import repo_root
from dipnet.io.survey import Survey, read_survey
from dipnet.model.predict import predict
from dipnet.model.train import load_checkpoint
from dipnet.synth import CLASS_INDEX

log = logging.getLogger("experiment-15")

RUN_NAME: Final = "image polarity"
WELLS: Final = (WELL_5832, WELL_16B)
DEFAULT_CHECKPOINT: Final = repo_root() / "models" / "dipnet-synthetic.pt"
HALF_WINDOW_M: Final = 0.65
"""Half the height of the strip predicted around each pick: about the 1.3 m strip
the network was trained on, so it sees a familiar context."""

MAX_PICKS_PER_WELL: Final = 400
"""Spread evenly through each well's log; enough that a share is known to a few points."""

TRACE_TOLERANCE_M: Final = 0.005
"""Pixels within this of the pick's sinusoid count as on it, as in `configs/alignment.yaml`."""

TYPES: Final = ("conductive_fracture", "resistive_fracture")
READINGS: Final = ("as published", "as read since GE-0073")
TABLE_HEADER: Final = (
    "| well | image read | expert class | picks | called conductive | called resistive | "
    "agreement | mean on-feature p on trace |\n|---|---|---|---|---|---|---|---|"
)


@dataclass(frozen=True)
class Tally:
    """Type-head calls on expert traces, for one well read one way."""

    calls: dict[str, Counter[str]]
    """Per expert class, the head's calls at its trace pixels that were marked on-feature."""

    on_feature_share: dict[str, float]
    """Per expert class, mean on-feature probability at its trace pixels."""

    picks: dict[str, int]

    def agreement(self, expert: str) -> float:
        calls = self.calls[expert]
        total = sum(calls[name] for name in TYPES)
        return calls[expert] / total if total else float("nan")


def _axis(well: str) -> ImageAxis:
    spec = wells.WELL_IMAGES[well]
    assert spec.axis is not None, f"{well} has no measured axis"
    frame, hand, offset = spec.axis
    return ImageAxis(ColumnFrame(frame), Handedness(hand), offset)


def trace_rows(pick: Pick, window: FmiImage, survey: Survey, axis: ImageAxis) -> np.ndarray:
    """For each column, which rows of ``window`` the pick's sinusoid passes within tolerance of."""
    plane, diameter = apparent_plane(pick, survey)
    angles = radial_angles_deg(axis, window.azimuth_deg, survey.at(pick.md_m))
    depth = sinusoid_depth_m(plane, angles, diameter)
    return np.abs(window.depth_m[:, None] - depth[None, :]) <= TRACE_TOLERANCE_M


def sample(picks: list[Pick], limit: int) -> list[Pick]:
    if len(picks) <= limit:
        return picks
    index = np.linspace(0, len(picks) - 1, limit).round().astype(int)
    return [picks[i] for i in index]


@dataclass(frozen=True)
class Reading:
    """What one tally reads: a network at a cut, on one well's image along one axis."""

    network: object
    threshold: float
    survey: Survey
    axis: ImageAxis


def tally(reading: Reading, image: FmiImage, picks: list[Pick]) -> Tally:
    names = {index: name for name, index in CLASS_INDEX.items()}
    calls: dict[str, Counter[str]] = {name: Counter() for name in TYPES}
    probability: dict[str, list[float]] = {name: [] for name in TYPES}
    counted: Counter[str] = Counter()
    for pick in picks:
        window = image.crop(pick.md_m - HALF_WINDOW_M, pick.md_m + HALF_WINDOW_M)
        on_trace = trace_rows(pick, window, reading.survey, reading.axis) & window.pad_mask
        if not on_trace.any():
            continue
        prediction = predict(reading.network, window)  # type: ignore[arg-type]
        counted[pick.feature_type] += 1
        probability[pick.feature_type].append(float(prediction.on_feature[on_trace].mean()))
        marked = on_trace & (prediction.on_feature > reading.threshold)
        for index in prediction.classes[marked]:
            calls[pick.feature_type][names.get(int(index), "other")] += 1
    return Tally(
        calls=calls,
        on_feature_share={
            k: float(np.mean(v)) if v else float("nan") for k, v in probability.items()
        },
        picks=dict(counted),
    )


def as_published(image: FmiImage) -> FmiImage:
    """The image as the file publishes it: undo `read_fmi`'s reflection."""
    return dataclasses.replace(image, image=DYNAMIC_FULL_SCALE + 1.0 - image.image)


def note(results: dict[str, dict[str, Tally]], checkpoint: Path, threshold: float) -> str:
    rows = []
    for well, by_reading in results.items():
        for reading, t in by_reading.items():
            for expert in TYPES:
                if not t.picks.get(expert):
                    continue
                c = t.calls[expert]
                rows.append(
                    f"| {well} | {reading} | `{expert}` | {t.picks[expert]} | "
                    f"{c['conductive_fracture']} | {c['resistive_fracture']} | "
                    f"{t.agreement(expert):.3f} | {t.on_feature_share[expert]:.3f} |"
                )
    table = "\n".join(rows)
    summary = []
    for well, by_reading in results.items():
        before, after = (by_reading[r].agreement("conductive_fracture") for r in READINGS)
        summary.append(
            f"On **{well}** the head calls the experts' conductive traces conductive "
            f"{before:.0%} of the time as published and {after:.0%} as read now."
        )
    return f"""\
Whether the network reads real FMI with the polarity it was trained on - the
type head's call on expert traces, with the image as published and as
`read_fmi` returns it since GE-0073 (`experiments/15_polarity.py`).

**How.** `{checkpoint.name}`, unchanged and trained on synthetic resistivity
only. Up to {MAX_PICKS_PER_WELL} picks per well, spread through the log; around
each a {2 * HALF_WINDOW_M:.1f} m strip is predicted and the pick's own sinusoid is drawn
on it with the image axis GE-0072 established, so the pixels read are the ones
the expert says the feature passes through. "Calls" count trace pixels the
on-feature head marks at {threshold:g} (`configs/predict.yaml`), split by what
the type head says they are.

{TABLE_HEADER}
{table}

{" ".join(summary)}

**What it says.** Sign is the only thing the generator gives the type head to
separate these two classes, so a head reading the image the right way up calls
conductive traces conductive. The comparison is the same weights on the same
pixels, read two ways; nothing was retrained.
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)
    from dipnet.model.predict import Thresholds  # noqa: PLC0415

    threshold = Thresholds.from_yaml().for_domain("real")
    loaded = load_checkpoint(args.checkpoint)
    threshold = threshold if threshold is not None else loaded.threshold
    network = loaded.network.eval()
    results: dict[str, dict[str, Tally]] = {}
    for well in WELLS:
        image = wells.read_well_image(well)
        path = wells.image_path(well)
        assert path is not None
        survey = read_survey(path)
        picks = sample([p for p in load_picks(well) if p.feature_type in TYPES], MAX_PICKS_PER_WELL)
        reading = Reading(network, threshold, survey, _axis(well))
        results[well] = {
            READINGS[0]: tally(reading, as_published(image), picks),
            READINGS[1]: tally(reading, image, picks),
        }
        for read_as, t in results[well].items():
            log.info(
                "%s %s: conductive agreement %.3f",
                well,
                read_as,
                t.agreement("conductive_fracture"),
            )
        del image
    body = note(results, args.checkpoint, threshold)
    print(body)
    if not args.no_record:
        print(f"recorded in {record_note(RUN_NAME, body)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
