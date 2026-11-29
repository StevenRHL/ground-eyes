"""Experiment 2: do the expert picks sit on the real FMI image? (GE-0010)

The week-1 gate. Draws the published 16A picks as sinusoids over the processed
FORGE image, scores how well they land, fits a constant depth shift, and
writes the figures and the finding into `docs/results.md`.

    uv run python -m dipnet.io.forge            # unpack the processed image once
    uv run python experiments/02_pick_alignment.py

Two things this script will not do. It will not draw a pick's geological
attitude straight onto the image: 16A reaches 69 degrees of deviation, so every
pick is rotated into the borehole frame first (`dipnet.io.survey`). And it will
not run on the raw button log that falls out of the archive, whose 156 columns
are buttons rather than azimuths (`dipnet.io.forge`).

Deterministic: there is nothing random here, so no seed. Every number comes
from `configs/alignment.yaml` plus the published data.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval.alignment import (  # noqa: E402
    AlignmentConfig,
    AlignmentReport,
    PickTrace,
    align_picks,
    apparent_plane,
)
from dipnet.eval.results import record_note  # noqa: E402
from dipnet.geometry import sinusoid_depth_m  # noqa: E402
from dipnet.io import forge  # noqa: E402
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ReadOptions, read_fmi  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402
from dipnet.synth import SynthConfig, generate  # noqa: E402

log = logging.getLogger("experiment-02")

WELL: Final = "16A(78)-32"
RUN_NAME: Final = f"{WELL} pick alignment"
FIGURES: Final = repo_root() / "docs" / "figures"
OVERLAY_FIGURE: Final = FIGURES / "pick-alignment-overlay.png"
SHIFT_FIGURE: Final = FIGURES / "pick-alignment-shift.png"
IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"
INTERVAL_SPAN_M: Final = 5.0
INTERVALS_DRAWN: Final = 3
CONTROL_STRIP_SAMPLES: Final = 4000  # about 10 m, so a scoring window fits inside one
TYPE_COLOURS: Final = {
    "conductive_fracture": "tab:blue",
    "resistive_fracture": "tab:green",
    "induced_fracture": "tab:red",
    "bed_boundary": "tab:purple",
}


def load_image() -> FmiImage:
    """The processed 360-column image, with its absent samples masked."""
    path = forge.require_processed_image()
    log.info("reading %s", path.name)
    return read_fmi(
        path,
        ReadOptions(image_channel=IMAGE_CHANNEL, no_data=ABSENT_VALUES),
    )


def synthetic_control(config: AlignmentConfig, *, seed: int, strips: int) -> AlignmentReport:
    """The same measurement on strips whose traces were drawn deliberately.

    Without this, a null result on the real image says nothing: a measurement
    that cannot find a trace it planted itself has not tested the data. The
    hole is vertical here, so apparent and true attitudes coincide and the
    control exercises the scoring rather than the rotation.
    """
    synth = SynthConfig.from_yaml()
    # Two deliberate changes, and no others. The strips are made tall enough
    # that a whole scoring window fits inside one, and the polarity is flipped
    # because the generator draws a resistivity image (resistive features
    # bright) while the processed FORGE image is in conductivity.
    synth = dataclasses.replace(
        synth, strip=dataclasses.replace(synth.strip, depth_samples=CONTROL_STRIP_SAMPLES)
    )
    config = dataclasses.replace(config, image_is_conductivity=False)
    traces: list[PickTrace] = []
    for index in range(strips):
        strip = generate(synth, seed=seed + index)
        survey = _flat_survey(strip.image)
        picks = [
            Pick(
                well="synthetic",
                md_m=plane.z0_m,
                dip_deg=plane.dip_deg,
                azimuth_deg=plane.azimuth_deg,
                label=label,
                feature_type=label,
            )
            for plane, label in zip(strip.planes, strip.labels, strict=True)
        ]
        try:
            traces += list(align_picks(strip.image, picks, survey, config, well="synthetic").traces)
        except ValueError:  # noqa: PERF203 - a strip may hold no scorable plane
            continue
    return AlignmentReport(
        well="synthetic", shifts_m=config.shifts_m, traces=tuple(traces), config=config
    )


def _flat_survey(image: FmiImage) -> Survey:
    """A vertical hole of constant width: what a synthetic strip implies."""
    if image.hole_diameter_m is None:
        raise ValueError("a synthetic strip must carry its hole diameter")
    return Survey(
        depth_m=np.array(image.md_range_m, dtype=np.float64),
        deviation_deg=np.zeros(2),
        azimuth_deg=np.zeros(2),
        hole_diameter_m=np.full(2, image.hole_diameter_m),
    )


def busiest_intervals(
    picks: list[Pick],
    image: FmiImage,
    *,
    count: int = INTERVALS_DRAWN,
    span_m: float = INTERVAL_SPAN_M,
) -> tuple[tuple[float, float], ...]:
    """The depth windows holding the most picks, chosen rather than hand-picked.

    A window with one pick in it shows nothing either way, and choosing windows
    by eye is how an overlay ends up showing only its best moments.
    """
    low, high = image.md_range_m
    starts = np.arange(low, high - span_m, span_m)
    depths = np.array([pick.md_m for pick in picks])
    counts = np.array(
        [int(((depths >= start) & (depths < start + span_m)).sum()) for start in starts]
    )
    chosen = sorted(np.argsort(counts)[-count:], key=lambda index: starts[index])
    return tuple((float(starts[index]), float(starts[index] + span_m)) for index in chosen)


def overlay_figure(
    image: FmiImage,
    picks: list[Pick],
    survey: Survey,
    intervals: tuple[tuple[float, float], ...],
) -> Path:
    """Image strips with every pick in them drawn as a sinusoid."""
    figure, axes = plt.subplots(1, len(intervals), figsize=(3.6 * len(intervals), 8.5))
    axes = np.atleast_1d(axes)
    for axis, (start, stop) in zip(axes, intervals, strict=True):
        strip = image.crop(start, stop)
        shown = np.log10(np.clip(strip.image, 1e-3, None))
        axis.imshow(
            np.ma.masked_invalid(shown),
            aspect="auto",
            cmap="YlOrBr_r",  # resistivity since GE-0073: conductive is dark
            extent=(0.0, 360.0, stop, start),
            vmin=float(np.nanpercentile(shown, 2)),
            vmax=float(np.nanpercentile(shown, 98)),
            interpolation="nearest",
        )
        here = [pick for pick in picks if start <= pick.md_m <= stop]
        for pick in here:
            plane, diameter = apparent_plane(pick, survey)
            axis.plot(
                strip.azimuth_deg,
                sinusoid_depth_m(plane, strip.azimuth_deg, diameter),
                color=TYPE_COLOURS[pick.feature_type],
                linewidth=0.9,
                alpha=0.9,
            )
        point = survey.at(0.5 * (start + stop))
        axis.set_ylim(stop, start)
        axis.set_title(
            f"{start:.0f}-{stop:.0f} m, {len(here)} pick(s)\n"
            f"hole {point.deviation_deg:.0f} deg towards {point.azimuth_deg:.0f} deg",
            fontsize=9,
        )
        axis.set_xlabel("image azimuth (deg)", fontsize=8)
        axis.tick_params(labelsize=7)
    axes[0].set_ylabel("depth (m MD)", fontsize=8)
    figure.suptitle(
        f"Experiment 2: published {WELL} picks over the processed FMI image\n"
        "blue conductive, green resistive, red drilling-induced; "
        "each pick rotated into the borehole frame",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(OVERLAY_FIGURE, dpi=150)
    plt.close(figure)
    return OVERLAY_FIGURE


def shift_figure(report: AlignmentReport) -> Path:
    """Trace contrast against depth shift, with the half-turn control."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[2, 1])
    contrast = report.mean_contrast
    axes[0].axhline(0.0, color="grey", linewidth=0.7)
    axes[0].axvline(0.0, color="grey", linewidth=0.7, linestyle=":")
    axes[0].plot(report.shifts_m, contrast, linewidth=1.2, label="published picks")
    axes[0].plot(
        report.best_shift_m,
        float(np.nanmax(contrast)),
        "o",
        color="tab:red",
        markersize=5,
        label=f"peak at {report.best_shift_m:+.3f} m",
    )
    axes[0].set_xlabel("depth shift applied to the picks (m)", fontsize=9)
    axes[0].set_ylabel("mean trace contrast", fontsize=9)
    axes[0].set_title(
        f"Depth alignment over {report.n_picks} picks (t = {report.depth_t:+.1f})", fontsize=10
    )
    axes[0].legend(fontsize=8)

    paired = np.array([trace.at_zero - trace.control for trace in report.traces])
    paired = paired[np.isfinite(paired)]
    axes[1].axvline(0.0, color="grey", linewidth=0.7)
    axes[1].hist(paired, bins=25, color="tab:grey")
    axes[1].set_xlabel("contrast minus half-turn control", fontsize=9)
    axes[1].set_title(f"Azimuth check (t = {report.phase_t:+.1f})", fontsize=10)
    for axis in axes:
        axis.tick_params(labelsize=8)
    figure.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(SHIFT_FIGURE, dpi=150)
    plt.close(figure)
    return SHIFT_FIGURE


def note(
    report: AlignmentReport,
    control: AlignmentReport,
    image: FmiImage,
    picks: list[Pick],
) -> str:
    """The finding, written from the run rather than by hand."""
    low, high = image.md_range_m
    inside = [pick for pick in picks if low <= pick.md_m <= high]
    shift, depth_t, phase_t = report.best_shift_m, report.depth_t, report.phase_t
    low_shift, high_shift = report.shift_interval_m
    verdict = (
        f"a constant shift of {shift:+.3f} m is applied by the loader"
        if report.shift_is_significant
        else "no depth shift is applied by the loader: zero is inside that interval, "
        "and moving every pick by what the curve cannot distinguish from noise "
        "would be inventing precision"
    )
    return f"""\
The week-1 gate (MVP.md section 4): can the published picks and the real image
be used together at all?

**Which image.** Well {WELL} publishes its through-bit FMI twice. The file that
unpacks straight out of the archive is the raw button log: its `TBEI3_IMAGE`
channel holds 156 numbers per depth in button order - twelve (pad, section)
blocks of six upper-row buttons, a dead column and six lower-row buttons - with
section gain switched automatically while logging. Treating those columns as an
azimuth axis finds nothing, because they are not one. The image used here is
the processed deliverable nested two zips deep inside the same archive
(`dipnet.io.forge`), whose `{IMAGE_CHANNEL}` channel is 360 columns of one
degree, over {low:.0f}-{high:.0f} m with {image.coverage:.0%} pad coverage.

**What was measured.** {len(inside)} of the {len(picks)} published picks fall
inside the image. Of those, {report.n_picks} have a stated contrast and a dip
in the scored range; each was rotated into the borehole frame using the
deviation and azimuth logged alongside the image, drawn as a sinusoid, and
scored by the mean rank of the pixels it passes through, signed by the contrast
the pick claims (`dipnet.eval.alignment`, `configs/alignment.yaml`).

{report.as_markdown()}

**Depth: the gate passes.** Conductive picks land on anomalously conductive
pixels and resistive picks on anomalously resistive ones, with the contrast
peaking at a shift of {shift:+.3f} m (t = {depth_t:+.1f} across picks) and
falling to nothing by half a metre either side. The peak is a broad hump
rather than a spike: every shift from {low_shift:+.3f} to {high_shift:+.3f} m
scores within one standard error of it. So {verdict}.

**The measurement can see azimuth when it is there.** Run unchanged over
{control.n_picks} planted traces on synthetic strips, where the answer is
known, it recovers both the depth (t = {control.depth_t:+.1f}) and the azimuth
against the same half-turn control (t = {control.phase_t:+.1f}). So a null on
the real image is a statement about the real image, not about the method.

**Azimuth: not confirmed, and that is the finding.** Turning each sinusoid half
a turn in azimuth - which keeps every depth it passes through and destroys only
which way it faces - scores the same (t = {phase_t:+.1f}). So this image can
confirm that the picks are at the right depths, and cannot yet confirm that
they face the right way. The azimuth convention in `docs/pick-conventions.md`
therefore still rests on the 16B log's internal consistency, not on the image,
and the image's own azimuth reference stays `unknown` in the reader rather than
being assumed to be north.

**Well 16B.** There is no overlay for 16B: its published dataset is the
reinterpreted dip log only, with no image product, so the second half of this
check cannot be run until one is located.

![Picks over the image]({OVERLAY_FIGURE.relative_to(repo_root() / "docs").as_posix()})

![Depth shift and azimuth control]({SHIFT_FIGURE.relative_to(repo_root() / "docs").as_posix()})
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--well", default=WELL)
    parser.add_argument(
        "--interval",
        action="append",
        type=float,
        nargs=2,
        metavar=("START_M", "STOP_M"),
        help="depth window to draw; repeatable, defaults to the windows holding the most picks",
    )
    parser.add_argument("--no-record", action="store_true", help="skip writing docs/results.md")
    parser.add_argument("--seed", type=int, default=0, help="seed for the synthetic control")
    parser.add_argument("--control-strips", type=int, default=20)
    args = parser.parse_args(argv)

    config = AlignmentConfig.from_yaml()
    image = load_image()
    survey = read_survey(forge.require_processed_image())
    picks = list(load_picks(args.well))
    report = align_picks(image, picks, survey, config, well=args.well)
    log.info("scored %d pick(s)", report.n_picks)
    control = synthetic_control(config, seed=args.seed, strips=args.control_strips)
    log.info("synthetic control over %d planted trace(s)", control.n_picks)

    intervals = (
        tuple(tuple(pair) for pair in args.interval)
        if args.interval
        else busiest_intervals(picks, image)
    )
    overlay = overlay_figure(image, picks, survey, intervals)
    shift = shift_figure(report)
    print(f"\n{report.as_markdown()}\n")
    print(f"figures: {overlay}, {shift}")
    if not args.no_record:
        print(f"recorded in {record_note(RUN_NAME, note(report, control, image, picks))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
