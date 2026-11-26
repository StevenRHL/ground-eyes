"""Export the static bundle the public demo serves (GE-0053).

ADR 0004 is the decision this implements. Vercel cannot run this stack - the
viewer is Streamlit and needs a process that stays alive, `JobStore` is in
memory, and `torch` is far past any serverless bundle cap - so the laptop
computes and Vercel serves the result as static files.

**Nothing here is a new pipeline.** The point of this script is to be a thin
driver over the code the API already runs, so that what the public page shows
and what `POST /interpret` would return cannot drift apart:

- `ge_worker.interpret.interpret_image` segments and fits, and emits contract
  records through `Pick.as_record` - so `picks.json` is the contract's shape by
  construction.
- `ge_worker.imagery.render_strip` renders the strip, pad gaps transparent,
  exactly as `GET /image/{run_id}` serves it.
- `ge_viewer.plots` draws all four pictures, so the page and the Streamlit
  viewer share one implementation. In particular MVP.md section 3's sinusoid
  equation stays in Python: `trace_depths` is checked against `dipnet` by
  `TestTraceAgreesWithDipnet`, and a JavaScript copy would have no such guard.
- `ge_viewer.app.sorted_for_review` fixes the queue order here, so the page
  does not re-derive "lowest confidence first".
- `dipnet.eval.results.read_result` supplies every published number, the way
  `experiments/build_proposal.py` does for the proposal. MVP.md section 11
  forbids reporting a figure no script produced, and a number typed into a web
  page is exactly that.

**Two kinds of output, and they must not be confused.** `runs.json` describes
*illustrations*: a window of real rock and what the model drew on it. Its pick
counts are not metrics - they are whatever that window happened to produce.
`results.json` holds the *measured* numbers, every one read from
`docs/results.md`. The page keeps them apart and so does this script.

Run it after any ticket that changes the checkpoint (GE-0049, GE-0020,
GE-0034); the manifest records the checkpoint and threshold per run, which is
what makes a stale bundle visible rather than silent.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["svg.hashsalt"] = "ground-eyes"
"""Fixed salt so SVG element ids are stable run to run, not random."""

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import path setup
    sys.path.insert(0, str(REPO_ROOT))

from dipnet.eval.alignment import to_borehole_frame  # noqa: E402
from dipnet.eval.results import read_result  # noqa: E402
from dipnet.eval.splits import DepthBlock, Split, block_strip, load_splits  # noqa: E402
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ReadOptions, read_fmi  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402
from dipnet.model.predict import Thresholds  # noqa: E402
from ge_viewer import plots  # noqa: E402
from ge_viewer.app import sorted_for_review  # noqa: E402
from ge_worker.imagery import render_strip  # noqa: E402
from ge_worker.interpret import ModelSegmenter, interpret_image, segmenter_from  # noqa: E402

if TYPE_CHECKING:
    from ge_contract import UncertaintyRecord
    from matplotlib.figure import Figure

log = logging.getLogger("export_web_demo")

OUTPUT_DIR: Final = REPO_ROOT / "apps" / "web" / "data"
IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"
DEFAULT_CHECKPOINT: Final = REPO_ROOT / "models" / "dipnet-synthetic.pt"

WINDOW_HEIGHT_M: Final = 10.0
"""Taller than the 2 m scoring block, because this one is read by eye.

The eval cuts 2 m blocks (`experiments/05_first_real_eval.py`) and every
*measured* number in `results.json` comes from those. A 2 m strip drawn nine
inches tall shows almost nothing, so the illustrations use a taller window.
This is exactly why a window's pick count is not published as a metric.
"""

REAL_WINDOWS: Final = 5
SYNTHETIC_SEED: Final = 9_001
"""Outside every training and validation seed range, so this strip is unseen."""

SIZE_BUDGET_BYTES: Final = 20 * 1024 * 1024
"""ADR 0004's budget for the whole bundle, asserted by a test."""

RESULT_ROWS: Final = (
    "05-model-real",
    "05-hough-real",
    "05-edge-ransac-real",
    "07-model-synthetic",
    "08-real-threshold",
    "13-fitter-gates",
)
"""The rows the page quotes. Each must exist in `docs/results.md`."""


def _save(figure: Figure, path: Path, *, fmt: str) -> None:
    """Write one figure, with every timestamp suppressed.

    Matplotlib stamps a creation date into both PNG and SVG, which would make
    every export differ from the last and turn a regenerated bundle into a
    noisy diff even when nothing changed. GE-0040 made the spreadsheet
    fixtures byte-reproducible for the same reason.
    """
    metadata = {"Date": None} if fmt == "svg" else {"Software": None}
    figure.savefig(path, format=fmt, dpi=150, metadata=metadata)


def _dump_json(payload: object, path: Path) -> None:
    """Deterministic JSON: sorted keys, fixed separators, trailing newline."""
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def _as_json(record: UncertaintyRecord) -> dict[str, Any]:
    payload: dict[str, Any] = record.model_dump(mode="json")
    return payload


@dataclass(frozen=True, slots=True)
class Window:
    """One illustration: a depth window, and what the model drew on it."""

    run_id: str
    well: str
    domain: str
    md_start_m: float
    md_stop_m: float
    threshold: float
    predicted: tuple[UncertaintyRecord, ...]
    expert: tuple[UncertaintyRecord, ...]
    hole_diameter_m: float | None

    @property
    def directory(self) -> str:
        return f"run-{self.run_id}"

    def manifest(self) -> dict[str, Any]:
        """What `runs.json` carries for this window.

        ``queue`` is the review order, computed here by
        ``sorted_for_review`` so the page never re-derives it. It holds depths
        rather than whole records: the records are already in ``picks.json``
        and duplicating them would let the two disagree.
        """
        queue = sorted_for_review(list(self.predicted))
        return {
            "id": self.run_id,
            "well": self.well,
            "domain": self.domain,
            "md_start_m": round(self.md_start_m, 3),
            "md_stop_m": round(self.md_stop_m, 3),
            "threshold": self.threshold,
            "hole_diameter_m": self.hole_diameter_m,
            "predicted_count": len(self.predicted),
            "expert_count": len(self.expert),
            "queue_md_m": [round(record.where.md_m, 3) for record in queue],
            "files": {
                "picks": f"{self.directory}/picks.json",
                "strip": f"{self.directory}/strip.png",
                "tadpole": f"{self.directory}/tadpole.svg",
                "stereonet": f"{self.directory}/stereonet.svg",
                "rose": f"{self.directory}/rose.svg",
            },
        }


def expert_records(
    picks: Sequence[Pick], survey: Survey, start_m: float, stop_m: float
) -> tuple[UncertaintyRecord, ...]:
    """Published picks inside one window, rotated and converted to records.

    Takes picks already filtered to the split by the caller, which reads the
    log once: `load_picks` parses a spreadsheet, and doing that per window
    would read the same file five times for the same answer.

    **The rotation is not optional.** A predicted pick's orientation is read
    off an unrolled image and is therefore in the borehole frame; a published
    pick is a geological attitude in the earth frame. At 16A's 68 degrees of
    deviation the two differ by a median of 75 degrees, so drawing them on one
    stereonet without `to_borehole_frame` would not be a strict comparison - it
    would not be a comparison of anything, and would read as chance however
    good the model was (GE-0028, `dipnet.eval.alignment`).
    """
    inside = [pick for pick in picks if start_m <= pick.md_m <= stop_m]
    return tuple(pick.as_record() for pick in to_borehole_frame(inside, survey))


@dataclass(frozen=True, slots=True)
class WindowSpec:
    """What to call a window and what to score it against.

    Grouped rather than passed as four more arguments: every caller sets all
    four together, and `run_id` without its `expert` is never meaningful.
    """

    run_id: str
    well: str
    domain: str
    expert: tuple[UncertaintyRecord, ...]


def export_window(
    image: FmiImage,
    segmenter: ModelSegmenter,
    spec: WindowSpec,
    *,
    out: Path,
) -> Window:
    """Run one window through the service's own path and write its five files."""
    predicted = interpret_image(image, segmenter, well=spec.well)
    strip = render_strip(image)

    directory = out / f"run-{spec.run_id}"
    directory.mkdir(parents=True, exist_ok=True)

    records = list(predicted)
    experts = list(spec.expert)
    # `ge_viewer.client.Strip.extent` builds this tuple for the Streamlit
    # viewer; `StripImage` carries the four bounds separately, so the same
    # ordering - azimuth across, depth down and inverted - is assembled here.
    extent = (
        strip.azimuth_start_deg,
        strip.azimuth_stop_deg,
        strip.md_stop_m,
        strip.md_start_m,
    )
    _save(
        plots.image_strip(strip.png, extent, records, strip.hole_diameter_m),
        directory / "strip.png",
        fmt="png",
    )
    _save(plots.tadpole(records), directory / "tadpole.svg", fmt="svg")
    _save(plots.stereonet(records, experts), directory / "stereonet.svg", fmt="svg")
    _save(plots.rose_diagram(records, experts), directory / "rose.svg", fmt="svg")

    _dump_json(
        {
            "records": [_as_json(record) for record in predicted],
            "experts": [_as_json(record) for record in spec.expert],
        },
        directory / "picks.json",
    )

    log.info(
        "%s: %d predicted, %d expert over %.1f-%.1f m",
        spec.run_id,
        len(predicted),
        len(spec.expert),
        strip.md_start_m,
        strip.md_stop_m,
    )
    return Window(
        run_id=spec.run_id,
        well=spec.well,
        domain=spec.domain,
        md_start_m=strip.md_start_m,
        md_stop_m=strip.md_stop_m,
        threshold=segmenter.threshold,
        predicted=predicted,
        expert=spec.expert,
        hole_diameter_m=strip.hole_diameter_m,
    )


def measured_results() -> dict[str, Any]:
    """Every published number the page quotes, read from `docs/results.md`.

    Not a copy: `read_result` parses the row the experiment wrote. If a rerun
    moves a number, the next export moves with it, and if a row is renamed this
    raises rather than publishing a stale figure.
    """
    rows: dict[str, Any] = {}
    for name in RESULT_ROWS:
        row = read_result(name)
        rows[name] = {
            "run": row.name,
            "well": row.well,
            "frame": row.frame,
            "tolerance_m": row.tolerance_m,
            "precision": row.precision,
            "recall": row.recall,
            "f1": row.f1,
            "orientation_within_10_deg": row.orientation_within_10_deg,
            "orientation_median_deg": row.orientation_median_deg,
            "orientation_p90_deg": row.orientation_p90_deg,
            "type_accuracy": row.type_accuracy,
            "calibration_error": row.calibration_error,
            "n_matched": row.n_matched,
            "n_expert": row.n_expert,
        }
    return rows


@dataclass(frozen=True, slots=True)
class RealWell:
    """The processed image, the survey beside it, and the split being shown.

    Carried together because a real block is useless without all three: the
    image has the pixels, the survey has the calipers and the deviation, and
    the split says which depths may be shown at all.
    """

    image: FmiImage
    survey: Survey
    split: Split

    def strip(self, block: DepthBlock) -> FmiImage:
        """One block, carrying the hole diameter measured across it.

        `block_strip` rather than `FmiImage.crop`: the processed file has six
        caliper curves and no single diameter, so the reader leaves
        `hole_diameter_m` unset and the fitter cannot turn an amplitude into a
        dip without it. The survey has the calipers.
        """
        return block_strip(self.image, self.survey, block)


def real_windows(
    well: RealWell,
    segmenter: ModelSegmenter,
    *,
    count: int,
    out: Path,
) -> list[Window]:
    """Windows spread across the blocks of 16A's test split that the expert logged.

    Blocks come from `Split.blocks`, which keeps only those lying wholly inside
    the split, so no exported window straddles the fine-tune boundary.

    **The selection rule, and why it is this one.** Candidates are restricted
    to blocks holding at least one published pick, then spread evenly across
    those. Selecting on the *expert* log is independent of how the model does:
    it says "show the depths a human logged a feature at", and whatever the
    model drew there is then unselected. Choosing windows by the model's own
    output - best F1, most picks, nicest-looking strip - would be
    cherry-picking, and a page built that way would misrepresent the model
    however carefully the numbers beside it were sourced.

    The first attempt spread windows across the whole split regardless, and two
    of five came back with no predictions and no expert picks at all: honest,
    and an illustration of nothing.
    """
    split = well.split
    blocks = split.blocks(well.image.md_range_m, WINDOW_HEIGHT_M)
    if not blocks:
        raise RuntimeError(f"no {WINDOW_HEIGHT_M:g} m block fits inside the {split.name} split")

    in_split = split.picks(load_picks(split.well))
    logged = [
        block
        for block in blocks
        if any(block.md_start_m <= pick.md_m <= block.md_stop_m for pick in in_split)
    ]
    if not logged:
        raise RuntimeError(f"no block of the {split.name} split holds a published pick")
    log.info(
        "%d of %d block(s) hold a published pick; showing %d",
        len(logged),
        len(blocks),
        min(count, len(logged)),
    )

    picked = [logged[index] for index in _spread(len(logged), count)]
    windows: list[Window] = []
    for order, block in enumerate(picked, start=1):
        windows.append(
            export_window(
                well.strip(block),
                segmenter,
                WindowSpec(
                    run_id=f"16a-{order:02d}",
                    well=split.well,
                    domain="real",
                    expert=expert_records(in_split, well.survey, block.md_start_m, block.md_stop_m),
                ),
                out=out,
            )
        )
    return windows


def _spread(total: int, count: int) -> list[int]:
    """`count` indices spread evenly across `total`, first and last included.

    Evenly spread rather than the first N, so the windows sample the whole
    logged interval instead of clustering at its shallow end.
    """
    if count >= total:
        return list(range(total))
    if count == 1:
        return [0]
    step = (total - 1) / (count - 1)
    return sorted({int(round(index * step)) for index in range(count)})


def synthetic_window(segmenter: ModelSegmenter, *, out: Path) -> Window:
    """One generated strip, scored by the same code at its own threshold.

    This is the most useful thing on the page. The same weights score pick F1
    0.749 at precision 1.000 on synthetic against 0.237 on real granite
    (`07-model-synthetic` against `05-model-real`), and that gap - not the
    headline - is the project's actual finding. Showing the two side by side
    makes it visible instead of argued.
    """
    from dipnet.synth import SynthConfig, generate  # noqa: PLC0415

    strip = generate(SynthConfig.from_yaml(), seed=SYNTHETIC_SEED)
    # The generator's exact planes stand in for the expert, which is the one
    # place in this program where "truth" is literal. Routed through `Pick`
    # so the conversion to a contract record is `Pick.as_record` - the same
    # one the real expert picks use - rather than a second mapping here.
    truth = tuple(
        Pick(
            well="synthetic",
            md_m=plane.z0_m,
            dip_deg=plane.dip_deg,
            azimuth_deg=plane.azimuth_deg,
            label=label,
            feature_type=label,
        ).as_record(source="synthetic-truth")
        for plane, label in zip(strip.planes, strip.labels, strict=True)
    )
    return export_window(
        strip.image,
        segmenter,
        WindowSpec(run_id="synthetic-01", well="synthetic", domain="synthetic", expert=truth),
        out=out,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--windows", type=int, default=REAL_WINDOWS)
    parser.add_argument(
        "--skip-real",
        action="store_true",
        help="synthetic only; for a machine without the FORGE download",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    out: Path = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    thresholds = Thresholds.from_yaml()
    windows: list[Window] = []

    if not args.skip_real:
        real_threshold = thresholds.for_domain("real")
        if real_threshold is None:
            raise RuntimeError(
                "configs/predict.yaml stores no real-domain threshold. GE-0033 measured "
                "the checkpoint's synthetic value as pick F1 0.054 against 0.273 on real "
                "rock, so exporting at it would publish the worse operating point."
            )
        segmenter = segmenter_from(args.checkpoint, threshold=real_threshold)
        splits = load_splits()
        from dipnet.io import forge  # noqa: PLC0415

        path = forge.require_processed_image()
        image = read_fmi(path, ReadOptions(image_channel=IMAGE_CHANNEL, no_data=ABSENT_VALUES))
        well = RealWell(image=image, survey=read_survey(path), split=splits.test_primary)
        windows.extend(real_windows(well, segmenter, count=args.windows, out=out))

    synthetic = segmenter_from(args.checkpoint, threshold=thresholds.for_domain("synthetic"))
    windows.append(synthetic_window(synthetic, out=out))

    _dump_json(
        {
            "checkpoint": args.checkpoint.name,
            "window_height_m": WINDOW_HEIGHT_M,
            "runs": [window.manifest() for window in windows],
        },
        out / "runs.json",
    )
    _dump_json(measured_results(), out / "results.json")

    total = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    log.info("%d run(s), %.2f MB in %s", len(windows), total / 1024 / 1024, out)
    if total > SIZE_BUDGET_BYTES:
        raise RuntimeError(
            f"bundle is {total / 1024 / 1024:.1f} MB, over ADR 0004's "
            f"{SIZE_BUDGET_BYTES / 1024 / 1024:.0f} MB budget"
        )


if __name__ == "__main__":  # pragma: no cover
    main()
